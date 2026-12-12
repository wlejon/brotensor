#include "api_internal.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using Value = bronze::Value;

thread_local std::vector<float> tl_download_f32;
thread_local std::vector<uint16_t> tl_download_u16;
thread_local std::vector<int8_t> tl_download_i8;

int32_t toI32Trunc(Value v) {
    double d = ev::toDouble(v);
    if (!std::isfinite(d)) return 0;
    return static_cast<int32_t>(static_cast<int64_t>(d));
}

GpuTensorHandle* unwrapGpuTensor(Value self, const char* label) {
    auto* h = toHandle(self);
    if (!h) {
        ev::throwTypeError(std::string(label) + ": not a GpuTensor");
    }
    return h;
}

// upload keeps the tensor's (rows, cols) when the data fills it exactly and
// otherwise becomes a (data_len, 1) column.
void computeUploadShape(const char* label, const brotensor::Tensor& t, size_t dataLen, int& r, int& c) {
    if (dataLen > static_cast<size_t>(INT32_MAX)) {
        ev::throwRangeError(std::string(label) + ": more than 2^31-1 elements");
    }
    r = t.rows;
    c = t.cols;
    if (static_cast<int64_t>(r) * c != static_cast<int64_t>(dataLen)) {
        r = static_cast<int>(dataLen);
        c = 1;
    }
}

uint32_t readArrayLength(Value obj, const char* label) {
    Value lenVal = ev::getProperty(obj, "length");
    if (!ev::isNumber(lenVal)) {
        ev::throwTypeError(std::string(label) + ": src must be a TypedArray or Array");
    }
    double d = ev::toDouble(lenVal);
    if (!std::isfinite(d) || d < 0.0 || d > static_cast<double>(INT32_MAX)) {
        ev::throwRangeError(std::string(label) + ": invalid array length");
    }
    return static_cast<uint32_t>(d);
}

template <typename Elem, typename ConvertFn>
void readHostElements(Value src, bronze::ElementKind fastKind, const char* label,
                      std::vector<Elem>& out, ConvertFn convert) {
    ev::TypedArrayInfo ta = ev::typedArrayInfo(src);
    if (ta.data && ta.elementKind == fastKind) {
        out.resize(ta.elementCount);
        if (ta.elementCount > 0) {
            std::memcpy(out.data(), ta.data, static_cast<size_t>(ta.elementCount) * sizeof(Elem));
        }
        return;
    }
    if (!ev::isObject(src)) {
        ev::throwTypeError(std::string(label) + ": src must be a TypedArray or Array");
    }
    ev::Persistent arr(src);
    uint32_t n = readArrayLength(arr.get(), label);
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = convert(ev::toDouble(ev::getElement(arr.get(), i)));
    }
}

// ---- GpuTensor methods / accessors -----------------------------------------

Value gpuTensorRowsGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "rows");
    return ev::fromDouble(h->tensor.rows);
}

Value gpuTensorColsGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "cols");
    return ev::fromDouble(h->tensor.cols);
}

Value gpuTensorSizeGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "size");
    return ev::fromDouble(h->tensor.size());
}

Value gpuTensorBytesGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "bytes");
    return ev::fromDouble(static_cast<double>(h->tensor.bytes()));
}

Value gpuTensorShapeGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "shape");
    ev::ArrayBuilder arr;
    if (!h->shape.empty()) {
        for (int64_t d : h->shape) arr.push(static_cast<double>(d));
    } else {
        arr.push(static_cast<double>(h->tensor.rows));
        arr.push(static_cast<double>(h->tensor.cols));
    }
    return arr.build();
}

Value gpuTensorShapeSet(Value self, std::span<const Value> args) {
    auto* h = unwrapGpuTensor(self, "shape");
    if (args.empty() || !ev::isObject(arg(args, 0)) || ev::isTypedArray(arg(args, 0)) || ev::isFunction(arg(args, 0))) {
        return ev::undefined();
    }
    ev::Persistent arr(arg(args, 0));
    Value lenVal = ev::getProperty(arr.get(), "length");
    if (!ev::isNumber(lenVal)) return ev::undefined();
    double lenD = ev::toDouble(lenVal);
    if (!std::isfinite(lenD) || lenD < 0.0 || lenD > 64.0) return ev::undefined();
    uint32_t n = static_cast<uint32_t>(lenD);
    std::vector<int64_t> next;
    next.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        double d = ev::toDouble(ev::getElement(arr.get(), i));
        next.push_back(std::isfinite(d) ? static_cast<int64_t>(d) : 0);
    }
    h->shape = std::move(next);
    return ev::undefined();
}

Value gpuTensorZero(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "zero");
    if (!h->tensor.empty()) {
        BROTENSOR_API_TRY
            h->tensor.zero();
        BROTENSOR_API_CATCH("zero")
    }
    return ev::undefined();
}

Value gpuTensorResize(Value self, std::span<const Value> args) {
    auto* h = unwrapGpuTensor(self, "resize");
    if (args.size() < 2 || ev::isUndefined(arg(args, 0)) || ev::isUndefined(arg(args, 1))) {
        ev::throwTypeError("resize(rows, cols, dtype?)");
    }
    int32_t rows = toI32Trunc(arg(args, 0));
    int32_t cols = toI32Trunc(arg(args, 1));
    brotensor::Dtype dt = (args.size() >= 3)
        ? parseDtypeValue(arg(args, 2), brotensor::Dtype::FP32, "resize")
        : brotensor::Dtype::FP32;
    if (rows < 0 || cols < 0) {
        ev::throwRangeError("resize: negative dimension");
    }
    if (static_cast<int64_t>(rows) * cols > INT32_MAX) {
        ev::throwRangeError("resize: rows*cols exceeds 2^31-1 elements");
    }
    BROTENSOR_API_TRY
        h->tensor.resize(rows, cols, dt);
    BROTENSOR_API_CATCH("resize")
    return ev::undefined();
}

Value gpuTensorDtype(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "dtype");
    return ev::fromUtf8(dtypeToString(h->tensor.dtype));
}

Value gpuTensorClone(Value self, std::span<const Value>) {
    auto* src = unwrapGpuTensor(self, "clone");
    auto dst = std::make_unique<GpuTensorHandle>();
    BROTENSOR_API_TRY
        dst->tensor = src->tensor.clone();
        dst->shape = src->shape;
    BROTENSOR_API_CATCH("clone")
    return g_gpuTensorClass.createInstance(std::move(dst));
}

Value gpuTensorUpload(Value self, std::span<const Value> args) {
    if (args.empty() || ev::isUndefined(arg(args, 0)) || ev::isNull(arg(args, 0))) {
        ev::throwTypeError("bro.tensor.GpuTensor.prototype.upload: src is required");
    }
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "upload");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(arg(args, 0));
    int r = 0, c = 0;
    if (ta.data && ta.elementKind == ev::elements::Float32) {
        computeUploadShape("upload", h->tensor, ta.elementCount, r, c);
        const float* ptr = reinterpret_cast<const float*>(ta.data);
        const size_t nbytes = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
        BROTENSOR_API_TRY
            if (!h->tensor.empty() && h->tensor.dtype == brotensor::Dtype::FP32 &&
                h->tensor.rows == r && h->tensor.cols == c &&
                (h->external_owner != nullptr || h->tensor.device == brotensor::default_device())) {
                h->tensor.copy_from_host_raw(ptr, nbytes);
            } else {
                h->external_owner.reset();
                h->tensor = brotensor::Tensor::from_host_on(brotensor::default_device(), ptr, r, c);
            }
        BROTENSOR_API_CATCH("upload")
        return ev::undefined();
    }
    std::vector<float> buf;
    readHostElements<float>(arg(args, 0), ev::elements::Float32, "upload", buf,
                            [](double d) { return static_cast<float>(d); });
    h = unwrapGpuTensor(selfP.get(), "upload");
    computeUploadShape("upload", h->tensor, buf.size(), r, c);
    const size_t nbytes = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
    BROTENSOR_API_TRY
        if (!h->tensor.empty() && h->tensor.dtype == brotensor::Dtype::FP32 &&
            h->tensor.rows == r && h->tensor.cols == c &&
            (h->external_owner != nullptr || h->tensor.device == brotensor::default_device())) {
            h->tensor.copy_from_host_raw(buf.data(), nbytes);
        } else {
            h->external_owner.reset();
            h->tensor = brotensor::Tensor::from_host_on(brotensor::default_device(), buf.data(), r, c);
        }
    BROTENSOR_API_CATCH("upload")
    return ev::undefined();
}

void copyTensorToF32(const brotensor::Tensor& t, float* dst, const char* label) {
    BROTENSOR_API_TRY
        if (t.dtype == brotensor::Dtype::FP32) {
            t.copy_to_host(dst);
        } else {
            auto host_t = t.to(brotensor::Device::CPU);
            brotensor::Tensor fp32_t = brotensor::Tensor::empty_on(
                brotensor::Device::CPU, t.rows, t.cols, brotensor::Dtype::FP32);
            brotensor::cast(host_t, fp32_t, brotensor::Dtype::FP32);
            fp32_t.copy_to_host(dst);
        }
    BROTENSOR_API_CATCH(label)
}

Value gpuTensorDownload(Value self, std::span<const Value> args) {
    auto* h = unwrapGpuTensor(self, "download");
    const size_t n = static_cast<size_t>(h->tensor.size());
    if (!args.empty() && !ev::isUndefined(arg(args, 0)) && !ev::isNull(arg(args, 0))) {
        ev::Persistent dstP(arg(args, 0));
        ev::TypedArrayInfo ta = ev::typedArrayInfo(dstP.get());
        if (!ta.data || ta.elementKind != ev::elements::Float32) {
            ev::throwTypeError("download(dst): dst must be a Float32Array (or omitted)");
        }
        if (ta.elementCount < n) {
            ev::throwRangeError("download(dst): dst holds " + std::to_string(ta.elementCount) +
                                " elements, tensor has " + std::to_string(n));
        }
        if (!h->tensor.empty()) {
            tl_download_f32.resize(n);
            copyTensorToF32(h->tensor, tl_download_f32.data(), "download(dst)");
            ev::TypedArrayInfo dstInfo = ev::typedArrayInfo(dstP.get());
            std::memcpy(dstInfo.data, tl_download_f32.data(), n * sizeof(float));
        }
        return dstP.get();
    }
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Float32, 0);
    }
    tl_download_f32.resize(n);
    copyTensorToF32(h->tensor, tl_download_f32.data(), "download");
    Value out = ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(n));
    ev::fillTypedArray(out, std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(tl_download_f32.data()), n * sizeof(float)));
    return out;
}

Value gpuTensorUploadFp16(Value self, std::span<const Value> args) {
    if (args.empty() || ev::isUndefined(arg(args, 0)) || ev::isNull(arg(args, 0))) {
        ev::throwTypeError("bro.tensor.GpuTensor.prototype.uploadFp16: data is required");
    }
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "uploadFp16");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(arg(args, 0));
    int r = 0, c = 0;
    if (ta.data && ta.elementKind == ev::elements::Uint16) {
        computeUploadShape("uploadFp16", h->tensor, ta.elementCount, r, c);
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(ta.data);
        BROTENSOR_API_TRY
            h->tensor = brotensor::Tensor::from_host_fp16_on(brotensor::default_device(), ptr, r, c);
        BROTENSOR_API_CATCH("uploadFp16")
        return ev::undefined();
    }
    std::vector<uint16_t> buf;
    readHostElements<uint16_t>(arg(args, 0), ev::elements::Uint16, "uploadFp16", buf,
                               [](double d) { return std::isfinite(d) ? static_cast<uint16_t>(static_cast<int64_t>(d)) : uint16_t{0}; });
    h = unwrapGpuTensor(selfP.get(), "uploadFp16");
    computeUploadShape("uploadFp16", h->tensor, buf.size(), r, c);
    BROTENSOR_API_TRY
        h->tensor = brotensor::Tensor::from_host_fp16_on(brotensor::default_device(), buf.data(), r, c);
    BROTENSOR_API_CATCH("uploadFp16")
    return ev::undefined();
}

Value gpuTensorDownloadFp16(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "downloadFp16");
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Uint16, 0);
    }
    const size_t n = static_cast<size_t>(h->tensor.size());
    tl_download_u16.resize(n);
    BROTENSOR_API_TRY
        if (h->tensor.dtype == brotensor::Dtype::FP16) {
            h->tensor.copy_to_host_fp16(tl_download_u16.data());
        } else {
            auto host_t = h->tensor.to(brotensor::Device::CPU);
            brotensor::Tensor fp16_t = brotensor::Tensor::empty_on(
                brotensor::Device::CPU, h->tensor.rows, h->tensor.cols, brotensor::Dtype::FP16);
            brotensor::cast(host_t, fp16_t, brotensor::Dtype::FP16);
            fp16_t.copy_to_host_fp16(tl_download_u16.data());
        }
    BROTENSOR_API_CATCH("downloadFp16")
    Value out = ev::createTypedArray(ev::elements::Uint16, static_cast<uint32_t>(n));
    ev::fillTypedArray(out, std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(tl_download_u16.data()), n * sizeof(uint16_t)));
    return out;
}

Value gpuTensorUploadInt8(Value self, std::span<const Value> args) {
    if (args.empty() || ev::isUndefined(arg(args, 0)) || ev::isNull(arg(args, 0))) {
        ev::throwTypeError("bro.tensor.GpuTensor.prototype.uploadInt8: data is required");
    }
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "uploadInt8");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(arg(args, 0));
    int r = 0, c = 0;
    if (ta.data && ta.elementKind == ev::elements::Int8) {
        computeUploadShape("uploadInt8", h->tensor, ta.elementCount, r, c);
        const int8_t* ptr = reinterpret_cast<const int8_t*>(ta.data);
        BROTENSOR_API_TRY
            h->tensor = brotensor::Tensor::from_host_int8_on(brotensor::default_device(), ptr, r, c);
        BROTENSOR_API_CATCH("uploadInt8")
        return ev::undefined();
    }
    std::vector<int8_t> buf;
    readHostElements<int8_t>(arg(args, 0), ev::elements::Int8, "uploadInt8", buf,
                             [](double d) { return std::isfinite(d) ? static_cast<int8_t>(static_cast<int64_t>(d)) : int8_t{0}; });
    h = unwrapGpuTensor(selfP.get(), "uploadInt8");
    computeUploadShape("uploadInt8", h->tensor, buf.size(), r, c);
    BROTENSOR_API_TRY
        h->tensor = brotensor::Tensor::from_host_int8_on(brotensor::default_device(), buf.data(), r, c);
    BROTENSOR_API_CATCH("uploadInt8")
    return ev::undefined();
}

Value gpuTensorDownloadInt8(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "downloadInt8");
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Int8, 0);
    }
    BROTENSOR_API_TRY
        auto host_t = h->tensor.to(brotensor::Device::CPU);
        tl_download_i8.resize(host_t.bytes());
        std::memcpy(tl_download_i8.data(), host_t.host_raw(), host_t.bytes());
    BROTENSOR_API_CATCH("downloadInt8")
    const size_t n = tl_download_i8.size();
    Value out = ev::createTypedArray(ev::elements::Int8, static_cast<uint32_t>(n));
    ev::fillTypedArray(out, std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(tl_download_i8.data()), n));
    return out;
}

// ---- namespace functions / properties --------------------------------------

bool tensorAvailable() {
    return true;
}

std::string tensorBackend() {
    std::string name = brotensor::device_name(brotensor::default_device());
    for (char& c : name) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return name;
}

void tensorInit() {
    BROTENSOR_API_TRY
        brotensor::init();
    BROTENSOR_API_CATCH("init")
}

void tensorSync() {
    BROTENSOR_API_TRY
        brotensor::sync_all();
    BROTENSOR_API_CATCH("sync")
}

Value tensorCreateTensor(Value, std::span<const Value> args) {
    if (args.empty() || ev::isUndefined(arg(args, 0))) {
        ev::throwRangeError("createTensor: invalid dims");
    }
    double rD = ev::toDouble(arg(args, 0));
    if (!std::isfinite(rD) || rD < 0.0 || rD > static_cast<double>(INT32_MAX)) {
        ev::throwRangeError("createTensor: invalid dims");
    }
    int32_t rows = static_cast<int32_t>(static_cast<int64_t>(rD));
    int32_t cols = 1;
    if (args.size() >= 2 && !ev::isUndefined(arg(args, 1))) {
        double cD = ev::toDouble(arg(args, 1));
        if (!std::isfinite(cD) || cD < 0.0 || cD > static_cast<double>(INT32_MAX)) {
            ev::throwRangeError("createTensor: invalid dims");
        }
        cols = static_cast<int32_t>(static_cast<int64_t>(cD));
    }
    brotensor::Dtype dt = (args.size() >= 3)
        ? parseDtypeValue(arg(args, 2), brotensor::Dtype::FP32, "createTensor")
        : brotensor::Dtype::FP32;
    if (static_cast<int64_t>(rows) * cols > INT32_MAX) {
        ev::throwRangeError("createTensor: rows*cols exceeds 2^31-1 elements");
    }
    auto h = std::make_unique<GpuTensorHandle>();
    if (rows > 0 && cols > 0) {
        BROTENSOR_API_TRY
            h->tensor = brotensor::Tensor::zeros_on(brotensor::default_device(), rows, cols, dt);
        BROTENSOR_API_CATCH("createTensor")
    }
    return g_gpuTensorClass.createInstance(std::move(h));
}

} // namespace

void installTensorCore(bronze::Value ns) {
    ev::Persistent nsP(ns);

    ev::bindClass<GpuTensorHandle>(true)
        .rawCtor(0, [](Value, std::span<const Value>) -> Value {
            return ev::throwTypeError(
                "bro.tensor.GpuTensor is not constructible: instances come from the natives that return one");
        })
        .rawProp("rows", &gpuTensorRowsGet)
        .rawProp("cols", &gpuTensorColsGet)
        .rawProp("size", &gpuTensorSizeGet)
        .rawProp("bytes", &gpuTensorBytesGet)
        .rawProp("shape", &gpuTensorShapeGet, &gpuTensorShapeSet)
        .rawMethod("zero", 0, &gpuTensorZero)
        .rawMethod("resize", 2, &gpuTensorResize)
        .rawMethod("dtype", 0, &gpuTensorDtype)
        .rawMethod("clone", 0, &gpuTensorClone)
        .rawMethod("upload", 1, &gpuTensorUpload)
        .rawMethod("download", 0, &gpuTensorDownload)
        .rawMethod("uploadFp16", 1, &gpuTensorUploadFp16)
        .rawMethod("downloadFp16", 0, &gpuTensorDownloadFp16)
        .rawMethod("uploadInt8", 1, &gpuTensorUploadInt8)
        .rawMethod("downloadInt8", 0, &gpuTensorDownloadInt8)
        .install();

    ev::ObjectBuilder dtypes;
    dtypes.set("fp32", static_cast<int32_t>(brotensor::Dtype::FP32));
    dtypes.set("fp16", static_cast<int32_t>(brotensor::Dtype::FP16));
    dtypes.set("int8", static_cast<int32_t>(brotensor::Dtype::INT8));
    dtypes.set("int32", static_cast<int32_t>(brotensor::Dtype::INT32));
    dtypes.set("bf16", static_cast<int32_t>(brotensor::Dtype::BF16));
    dtypes.set("f64", static_cast<int32_t>(brotensor::Dtype::F64));
    dtypes.set("fp8_e4m3", static_cast<int32_t>(brotensor::Dtype::FP8_E4M3));

    {
        ev::ObjectBuilder nsB(nsP.get());
        nsB.set("GpuTensor", g_gpuTensorClass.constructor());
        nsB.set("dtype", dtypes.build());
    }

    ev::bindNamespace(nsP.get(), "bro.tensor")
        .prop<&tensorAvailable>("available")
        .prop<&tensorBackend>("backend")
        .fn<&tensorInit>("init")
        .fn<&tensorSync>("sync")
        .rawFn("createTensor", 1, &tensorCreateTensor);
}

} // namespace brotensor::api
