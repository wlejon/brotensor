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

int32_t toI32Trunc(Value v) {
    double d = ev::toDouble(v);
    if (!std::isfinite(d)) return 0;
    const double t = std::trunc(d);
    if (t < static_cast<double>(INT32_MIN) || t > static_cast<double>(INT32_MAX)) {
        // Wrap modularly like JS ToInt32 without triggering float-cast-overflow UB.
        const double m = std::fmod(t, 4294967296.0);
        int64_t i = static_cast<int64_t>(m);
        if (i >= 2147483648LL) i -= 4294967296LL;
        else if (i < -2147483648LL) i += 4294967296LL;
        return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(t);
}

int32_t toNonNegI32Checked(Value v, const char* label) {
    double d = ev::toDouble(v);
    if (!std::isfinite(d)) {
        ev::throwRangeError(std::string(label) + ": dimension must be finite");
    }
    const double t = std::trunc(d);
    if (t < 0.0 || t > static_cast<double>(INT32_MAX)) {
        ev::throwRangeError(std::string(label) + ": dimension out of range");
    }
    return static_cast<int32_t>(t);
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
    int64_t prod = 1;
    bool validProd = (n > 0);
    for (uint32_t i = 0; i < n; ++i) {
        double d = ev::toDouble(ev::getElement(arr.get(), i));
        constexpr double kMaxI64D = 9223372036854774784.0;
        constexpr double kMinI64D = -9223372036854775808.0;
        int64_t dim = (std::isfinite(d) && d >= kMinI64D && d <= kMaxI64D) ? static_cast<int64_t>(d) : 0;
        next.push_back(dim);
        if (dim < 0 || (dim > 0 && prod > INT64_MAX / dim)) {
            validProd = false;
        } else {
            prod *= dim;
        }
    }
    if (validProd && prod == static_cast<int64_t>(h->tensor.size())) {
        int64_t r = next[0];
        int64_t c = (n == 1) ? 1 : (r > 0 ? prod / r : 0);
        if (r >= 0 && r <= INT32_MAX && c >= 0 && c <= INT32_MAX) {
            h->tensor.rows = static_cast<int>(r);
            h->tensor.cols = static_cast<int>(c);
        }
    }
    h->shape = std::move(next);
    return ev::undefined();
}

Value gpuTensorReshape(Value self, std::span<const Value> args) {
    auto* h = unwrapGpuTensor(self, "reshape");
    if (args.size() < 2 || ev::isUndefined(arg(args, 0)) || ev::isUndefined(arg(args, 1))) {
        ev::throwTypeError("reshape(rows, cols)");
    }
    int32_t rows = toNonNegI32Checked(arg(args, 0), "reshape");
    int32_t cols = toNonNegI32Checked(arg(args, 1), "reshape");
    const int64_t want = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    const int64_t cur = static_cast<int64_t>(h->tensor.size());
    if (want != cur) {
        ev::throwRangeError("reshape: rows*cols (" + std::to_string(want) +
                            ") != tensor.size (" + std::to_string(cur) + ")");
    }
    h->tensor.rows = rows;
    h->tensor.cols = cols;
    h->shape = {rows, cols};
    return self;
}

Value gpuTensorView(Value self, std::span<const Value> args) {
    auto* h = unwrapGpuTensor(self, "view");
    if (args.size() < 2 || ev::isUndefined(arg(args, 0)) || ev::isUndefined(arg(args, 1))) {
        ev::throwTypeError("view(elemOffset, rows, cols?)");
    }
    if (h->disposed) {
        ev::throwError("view: tensor has been disposed");
    }
    const int esz = brotensor::dtype_size_bytes(h->tensor.dtype);
    if (esz <= 0) {
        ev::throwTypeError("view: sub-views are not supported for block-quantized dtypes");
    }
    const int32_t elemOffset = toNonNegI32Checked(arg(args, 0), "view");
    const int32_t rows = toNonNegI32Checked(arg(args, 1), "view");
    const int32_t cols = (args.size() >= 3 && !ev::isUndefined(arg(args, 2)))
        ? toNonNegI32Checked(arg(args, 2), "view")
        : 1;
    const int64_t subCount = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    if (subCount > INT32_MAX) {
        ev::throwRangeError("view: rows*cols exceeds 2^31-1 elements");
    }
    const int64_t total = static_cast<int64_t>(h->tensor.size());
    if (static_cast<int64_t>(elemOffset) + subCount > total) {
        ev::throwRangeError("view: slice [" + std::to_string(elemOffset) + ", " +
                            std::to_string(static_cast<int64_t>(elemOffset) + subCount) +
                            ") exceeds tensor size " + std::to_string(total));
    }
    if (!h->external_owner && h->tensor.data != nullptr) {
        auto owner = std::make_shared<brotensor::Tensor>(std::move(h->tensor));
        h->tensor = brotensor::Tensor::view(owner->device, owner->data, owner->rows, owner->cols, owner->dtype);
        h->external_owner = std::move(owner);
    }
    void* subPtr = nullptr;
    if (subCount > 0) {
        const size_t byteOff = static_cast<size_t>(elemOffset) * static_cast<size_t>(esz);
        subPtr = static_cast<void*>(static_cast<uint8_t*>(h->tensor.data) + byteOff);
    }
    brotensor::Tensor sub = brotensor::Tensor::view(h->tensor.device, subPtr, rows, cols, h->tensor.dtype);
    auto child = std::make_unique<GpuTensorHandle>(
        std::move(sub), std::vector<int64_t>{rows, cols}, h->external_owner);
    return g_gpuTensorClass.createInstance(std::move(child));
}

Value gpuTensorDispose(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "dispose");
    h->tensor = brotensor::Tensor{};
    h->shape.clear();
    h->external_owner.reset();
    h->disposed = true;
    return ev::undefined();
}

Value gpuTensorDeviceGet(Value self, std::span<const Value>) {
    auto* h = unwrapGpuTensor(self, "device");
    return ev::fromUtf8(deviceToString(h->tensor.device));
}

Value gpuTensorTo(Value self, std::span<const Value> args) {
    auto* src = unwrapGpuTensor(self, "to");
    if (args.empty() || !ev::isString(arg(args, 0))) {
        ev::throwTypeError("to(device): device string required (e.g. 'cpu', 'vulkan', 'cuda:0')");
    }
    if (src->disposed) {
        ev::throwError("to: tensor has been disposed");
    }
    brotensor::Device target = parseDeviceValue(arg(args, 0), src->tensor.device, "to");
    auto dst = std::make_unique<GpuTensorHandle>();
    BROTENSOR_API_TRY
        dst->tensor = src->tensor.to(target);
        dst->shape = src->shape;
    BROTENSOR_API_CATCH("to")
    return g_gpuTensorClass.createInstance(std::move(dst));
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
    int32_t rows = toNonNegI32Checked(arg(args, 0), "resize");
    int32_t cols = toNonNegI32Checked(arg(args, 1), "resize");
    brotensor::Dtype dt = (args.size() >= 3)
        ? parseDtypeValue(arg(args, 2), brotensor::Dtype::FP32, "resize")
        : brotensor::Dtype::FP32;
    if (static_cast<int64_t>(rows) * cols > INT32_MAX) {
        ev::throwRangeError("resize: rows*cols exceeds 2^31-1 elements");
    }
    BROTENSOR_API_TRY
        if (h->external_owner) {
            brotensor::Device dev = h->tensor.device;
            h->tensor = brotensor::Tensor{};
            h->external_owner.reset();
            if (rows > 0 && cols > 0) {
                h->tensor = brotensor::Tensor::zeros_on(dev, rows, cols, dt);
            }
        } else {
            h->tensor.resize(rows, cols, dt);
        }
        h->shape = {rows, cols};
        h->disposed = false;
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
                // Build the new tensor before letting the old owner go: if this throws
                // (out of memory) the handle keeps a tensor whose memory is still owned,
                // and a source that views the owner's memory is read before it is freed.
                brotensor::Tensor fresh = brotensor::Tensor::from_host_on(brotensor::default_device(), ptr, r, c);
                h->tensor = std::move(fresh);
                h->external_owner.reset();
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
            // Build the new tensor before letting the old owner go: if this throws
            // (out of memory) the handle keeps a tensor whose memory is still owned,
            // and a source that views the owner's memory is read before it is freed.
            brotensor::Tensor fresh = brotensor::Tensor::from_host_on(brotensor::default_device(), buf.data(), r, c);
            h->tensor = std::move(fresh);
            h->external_owner.reset();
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
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "download");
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
            copyTensorToF32(h->tensor, reinterpret_cast<float*>(ta.data), "download(dst)");
        }
        return dstP.get();
    }
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Float32, 0);
    }
    ev::Persistent outP(ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(n)));
    h = unwrapGpuTensor(selfP.get(), "download");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(outP.get());
    copyTensorToF32(h->tensor, reinterpret_cast<float*>(ta.data), "download");
    return outP.get();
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
            // Build the new tensor before letting the old owner go: if this throws
            // (out of memory) the handle keeps a tensor whose memory is still owned,
            // and a source that views the owner's memory is read before it is freed.
            brotensor::Tensor fresh = brotensor::Tensor::from_host_fp16_on(brotensor::default_device(), ptr, r, c);
            h->tensor = std::move(fresh);
            h->external_owner.reset();
        BROTENSOR_API_CATCH("uploadFp16")
        return ev::undefined();
    }
    std::vector<uint16_t> buf;
    readHostElements<uint16_t>(arg(args, 0), ev::elements::Uint16, "uploadFp16", buf,
                               [](double d) {
                                   if (!std::isfinite(d)) return uint16_t{0};
                                   const double m = std::fmod(std::trunc(d), 65536.0);
                                   return static_cast<uint16_t>(static_cast<int32_t>(m < 0.0 ? m + 65536.0 : m));
                               });
    h = unwrapGpuTensor(selfP.get(), "uploadFp16");
    computeUploadShape("uploadFp16", h->tensor, buf.size(), r, c);
    BROTENSOR_API_TRY
        // Build the new tensor before letting the old owner go: if this throws
        // (out of memory) the handle keeps a tensor whose memory is still owned,
        // and a source that views the owner's memory is read before it is freed.
        brotensor::Tensor fresh = brotensor::Tensor::from_host_fp16_on(brotensor::default_device(), buf.data(), r, c);
        h->tensor = std::move(fresh);
        h->external_owner.reset();
    BROTENSOR_API_CATCH("uploadFp16")
    return ev::undefined();
}

Value gpuTensorDownloadFp16(Value self, std::span<const Value>) {
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "downloadFp16");
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Uint16, 0);
    }
    const size_t n = static_cast<size_t>(h->tensor.size());
    ev::Persistent outP(ev::createTypedArray(ev::elements::Uint16, static_cast<uint32_t>(n)));
    h = unwrapGpuTensor(selfP.get(), "downloadFp16");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(outP.get());
    auto* dst = reinterpret_cast<uint16_t*>(ta.data);
    BROTENSOR_API_TRY
        if (h->tensor.dtype == brotensor::Dtype::FP16) {
            h->tensor.copy_to_host_fp16(dst);
        } else {
            auto host_t = h->tensor.to(brotensor::Device::CPU);
            brotensor::Tensor fp16_t = brotensor::Tensor::empty_on(
                brotensor::Device::CPU, h->tensor.rows, h->tensor.cols, brotensor::Dtype::FP16);
            brotensor::cast(host_t, fp16_t, brotensor::Dtype::FP16);
            fp16_t.copy_to_host_fp16(dst);
        }
    BROTENSOR_API_CATCH("downloadFp16")
    return outP.get();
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
    ev::Persistent selfP(self);
    auto* h = unwrapGpuTensor(selfP.get(), "downloadInt8");
    if (h->tensor.empty()) {
        return ev::createTypedArray(ev::elements::Int8, 0);
    }
    const size_t n = static_cast<size_t>(h->tensor.bytes());
    ev::Persistent outP(ev::createTypedArray(ev::elements::Int8, static_cast<uint32_t>(n)));
    h = unwrapGpuTensor(selfP.get(), "downloadInt8");
    ev::TypedArrayInfo ta = ev::typedArrayInfo(outP.get());
    BROTENSOR_API_TRY
        auto host_t = h->tensor.to(brotensor::Device::CPU);
        if (ta.data && host_t.bytes() > 0) {
            std::memcpy(ta.data, host_t.host_raw(), std::min<size_t>(n, host_t.bytes()));
        }
    BROTENSOR_API_CATCH("downloadInt8")
    return outP.get();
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
    brotensor::Device dev = (args.size() >= 4)
        ? parseDeviceValue(arg(args, 3), brotensor::default_device(), "createTensor")
        : brotensor::default_device();
    if (static_cast<int64_t>(rows) * cols > INT32_MAX) {
        ev::throwRangeError("createTensor: rows*cols exceeds 2^31-1 elements");
    }
    auto h = std::make_unique<GpuTensorHandle>();
    if (rows > 0 && cols > 0) {
        BROTENSOR_API_TRY
            h->tensor = brotensor::Tensor::zeros_on(dev, rows, cols, dt);
        BROTENSOR_API_CATCH("createTensor")
    } else {
        h->tensor.device = dev;
        h->tensor.dtype = dt;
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
        .prop<&GpuTensorHandle::rowsGet>("rows")
        .prop<&GpuTensorHandle::colsGet>("cols")
        .prop<&GpuTensorHandle::sizeGet>("size")
        .prop<&GpuTensorHandle::bytesGet>("bytes")
        .prop<&GpuTensorHandle::disposedGet>("disposed")
        .rawProp("device", &gpuTensorDeviceGet, nullptr)
        .rawProp("shape", &gpuTensorShapeGet, &gpuTensorShapeSet)
        .rawMethod("zero", 0, &gpuTensorZero)
        .rawMethod("resize", 2, &gpuTensorResize)
        .rawMethod("reshape", 2, &gpuTensorReshape)
        .rawMethod("view", 2, &gpuTensorView)
        .rawMethod("dispose", 0, &gpuTensorDispose)
        .rawMethod("to", 1, &gpuTensorTo)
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
    dtypes.set("fp8_e5m2", static_cast<int32_t>(brotensor::Dtype::FP8_E5M2));
    dtypes.set("q4_0", static_cast<int32_t>(brotensor::Dtype::Q4_0));
    dtypes.set("q5_0", static_cast<int32_t>(brotensor::Dtype::Q5_0));
    dtypes.set("q8_0", static_cast<int32_t>(brotensor::Dtype::Q8_0));
    dtypes.set("q4_k", static_cast<int32_t>(brotensor::Dtype::Q4_K));
    dtypes.set("q5_k", static_cast<int32_t>(brotensor::Dtype::Q5_K));
    dtypes.set("q6_k", static_cast<int32_t>(brotensor::Dtype::Q6_K));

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
