#pragma once

#include "brotensor/tensor.h"
#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/gguf.h"
#include "brotensor/cuda_graph.h"
#include "embed/embed.h"
#include "embed/embed_access.h"
#include "embed/embed_bind.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

inline bronze::embed::HostClass g_gpuTensorClass;
inline bronze::embed::HostClass g_safetensorsClass;
inline bronze::embed::HostClass g_ggufClass;
inline bronze::embed::HostClass g_graphClass;

struct GpuTensorHandle {
    brotensor::Tensor tensor;
    std::vector<int64_t> shape;
    std::shared_ptr<void> external_owner;
    bool disposed = false;

    GpuTensorHandle() = default;
    GpuTensorHandle(brotensor::Tensor&& t, std::vector<int64_t> s = {}, std::shared_ptr<void> owner = {})
        : tensor(std::move(t)), shape(std::move(s)), external_owner(std::move(owner)) {}
    ~GpuTensorHandle() {
        tensor = brotensor::Tensor{};
        external_owner.reset();
    }
    GpuTensorHandle(const GpuTensorHandle&) = delete;
    GpuTensorHandle& operator=(const GpuTensorHandle&) = delete;

    double rowsGet() const noexcept { return static_cast<double>(tensor.rows); }
    double colsGet() const noexcept { return static_cast<double>(tensor.cols); }
    double sizeGet() const noexcept { return static_cast<double>(tensor.size()); }
    double bytesGet() const noexcept { return static_cast<double>(tensor.bytes()); }
    bool disposedGet() const noexcept { return disposed; }
};

struct SafetensorsHandle {
    std::unique_ptr<brotensor::safetensors::File> file;
};

struct GgufHandle {
    std::unique_ptr<brotensor::gguf::File> file;
};

struct GraphHandle {
    std::unique_ptr<brotensor::CudaGraph> graph;
    bool disposed = false;
};

} // namespace brotensor::api

BRONZE_DECLARE_CLASS_TRAITS(brotensor::api::GpuTensorHandle,
                            brotensor::api::g_gpuTensorClass,
                            "GpuTensor");
BRONZE_DECLARE_CLASS_TRAITS(brotensor::api::SafetensorsHandle,
                            brotensor::api::g_safetensorsClass,
                            "SafetensorsFile");
BRONZE_DECLARE_CLASS_TRAITS(brotensor::api::GgufHandle,
                            brotensor::api::g_ggufClass,
                            "GgufFile");
BRONZE_DECLARE_CLASS_TRAITS(brotensor::api::GraphHandle,
                            brotensor::api::g_graphClass,
                            "GpuGraph");

namespace brotensor::api {

inline bronze::Value arg(std::span<const bronze::Value> args, size_t idx) {
    return idx < args.size() ? args[idx] : bronze::embed::undefined();
}

// ---- handle unwrapping -----------------------------------------------------

inline GpuTensorHandle* toHandle(bronze::Value v) {
    return static_cast<GpuTensorHandle*>(g_gpuTensorClass.unwrap(v));
}

inline brotensor::Tensor* toTensor(bronze::Value v) {
    auto* h = toHandle(v);
    return h ? &h->tensor : nullptr;
}

inline GpuTensorHandle* requireHandle(bronze::Value v, const char* label,
                                      const char* argName = "tensor") {
    auto* h = toHandle(v);
    if (!h) {
        bronze::embed::throwTypeError(std::string(label) + ": " + argName +
                                      " must be a GpuTensor");
    }
    return h;
}

inline brotensor::Tensor* requireTensor(bronze::Value v, const char* label,
                                        const char* argName = "tensor") {
    return &requireHandle(v, label, argName)->tensor;
}

// Nullable tensor slots (mask|null, bias|null, ...): null/undefined -> nullptr;
// any non-nullish non-GpuTensor throws TypeError.
inline brotensor::Tensor* optionalTensor(bronze::Value v, const char* label,
                                         const char* argName = "tensor") {
    if (bronze::embed::isNull(v) || bronze::embed::isUndefined(v)) return nullptr;
    return requireTensor(v, label, argName);
}

inline const float* maskPtr(const brotensor::Tensor* t) {
    return t ? static_cast<const float*>(t->data) : nullptr;
}

inline const float* maskPtrVal(bronze::Value v, const char* label = "op",
                               const char* argName = "mask") {
    return maskPtr(optionalTensor(v, label, argName));
}

// ---- error helpers ---------------------------------------------------------

[[noreturn]] inline void setError(const std::string& msg) {
    bronze::embed::throwError(msg);
}

// IMPORTANT: Run argument validation BEFORE BROTENSOR_API_TRY so embed throws
// are never caught and re-wrapped by `catch (const std::exception&)`, and never
// call `throwError` inside a C++ `catch` block (MSVC ABI rule).
#define BROTENSOR_API_TRY \
    { \
        std::string _bro_api_err_; \
        try {
#define BROTENSOR_API_CATCH(label) \
        } catch (const std::exception& _e_) { \
            _bro_api_err_ = std::string(label) + ": " + _e_.what(); \
        } \
        if (!_bro_api_err_.empty()) { \
            ::bronze::embed::throwError(_bro_api_err_); \
        } \
    }

// ---- dtype / scalar parsing ------------------------------------------------

inline brotensor::Dtype parseDtype(const char* dt) {
    if (!dt) return brotensor::Dtype::FP32;
    if (std::strcmp(dt, "fp32") == 0 || std::strcmp(dt, "f32") == 0) return brotensor::Dtype::FP32;
    if (std::strcmp(dt, "fp16") == 0 || std::strcmp(dt, "f16") == 0) return brotensor::Dtype::FP16;
    if (std::strcmp(dt, "bf16") == 0) return brotensor::Dtype::BF16;
    if (std::strcmp(dt, "int8") == 0 || std::strcmp(dt, "i8") == 0) return brotensor::Dtype::INT8;
    if (std::strcmp(dt, "int32") == 0 || std::strcmp(dt, "i32") == 0) return brotensor::Dtype::INT32;
    if (std::strcmp(dt, "f64") == 0 || std::strcmp(dt, "fp64") == 0) return brotensor::Dtype::F64;
    if (std::strcmp(dt, "fp8_e4m3") == 0 || std::strcmp(dt, "fp8") == 0) return brotensor::Dtype::FP8_E4M3;
    if (std::strcmp(dt, "fp8_e5m2") == 0 || std::strcmp(dt, "f8_e5m2") == 0) return brotensor::Dtype::FP8_E5M2;
    if (std::strcmp(dt, "q4_0") == 0) return brotensor::Dtype::Q4_0;
    if (std::strcmp(dt, "q5_0") == 0) return brotensor::Dtype::Q5_0;
    if (std::strcmp(dt, "q8_0") == 0) return brotensor::Dtype::Q8_0;
    if (std::strcmp(dt, "q4_k") == 0) return brotensor::Dtype::Q4_K;
    if (std::strcmp(dt, "q5_k") == 0) return brotensor::Dtype::Q5_K;
    if (std::strcmp(dt, "q6_k") == 0) return brotensor::Dtype::Q6_K;
    return brotensor::Dtype::FP32;
}

inline brotensor::Dtype parseDtypeValue(bronze::Value v,
                                        brotensor::Dtype def = brotensor::Dtype::FP32,
                                        const char* label = "tensor") {
    if (bronze::embed::isUndefined(v) || bronze::embed::isNull(v)) return def;
    if (bronze::embed::isNumber(v)) {
        double d = bronze::embed::toDouble(v);
        if (!std::isfinite(d)) {
            bronze::embed::throwRangeError(std::string(label) + ": invalid dtype");
        }
        int code = static_cast<int>(d);
        if (static_cast<double>(code) != d) {
            bronze::embed::throwRangeError(std::string(label) + ": invalid dtype");
        }
        switch (static_cast<brotensor::Dtype>(code)) {
            case brotensor::Dtype::FP32:
            case brotensor::Dtype::FP16:
            case brotensor::Dtype::INT8:
            case brotensor::Dtype::INT32:
            case brotensor::Dtype::BF16:
            case brotensor::Dtype::F64:
            case brotensor::Dtype::FP8_E4M3:
            case brotensor::Dtype::FP8_E5M2:
            case brotensor::Dtype::Q4_0:
            case brotensor::Dtype::Q4_1:
            case brotensor::Dtype::Q5_0:
            case brotensor::Dtype::Q5_1:
            case brotensor::Dtype::Q8_0:
            case brotensor::Dtype::Q8_1:
            case brotensor::Dtype::Q2_K:
            case brotensor::Dtype::Q3_K:
            case brotensor::Dtype::Q4_K:
            case brotensor::Dtype::Q5_K:
            case brotensor::Dtype::Q6_K:
            case brotensor::Dtype::Q8_K:
                return static_cast<brotensor::Dtype>(code);
            default:
                bronze::embed::throwRangeError(std::string(label) + ": unsupported dtype code " +
                                               std::to_string(code));
        }
    }
    if (bronze::embed::isString(v)) {
        std::string s = bronze::embed::toUtf8(v);
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
        if (s == "fp32" || s == "f32") return brotensor::Dtype::FP32;
        if (s == "fp16" || s == "f16") return brotensor::Dtype::FP16;
        if (s == "bf16") return brotensor::Dtype::BF16;
        if (s == "int8" || s == "i8") return brotensor::Dtype::INT8;
        if (s == "int32" || s == "i32") return brotensor::Dtype::INT32;
        if (s == "f64" || s == "fp64") return brotensor::Dtype::F64;
        if (s == "fp8_e4m3" || s == "f8_e4m3" || s == "fp8") return brotensor::Dtype::FP8_E4M3;
        if (s == "fp8_e5m2" || s == "f8_e5m2") return brotensor::Dtype::FP8_E5M2;
        if (s == "q4_0") return brotensor::Dtype::Q4_0;
        if (s == "q4_1") return brotensor::Dtype::Q4_1;
        if (s == "q5_0") return brotensor::Dtype::Q5_0;
        if (s == "q5_1") return brotensor::Dtype::Q5_1;
        if (s == "q8_0") return brotensor::Dtype::Q8_0;
        if (s == "q8_1") return brotensor::Dtype::Q8_1;
        if (s == "q2_k") return brotensor::Dtype::Q2_K;
        if (s == "q3_k") return brotensor::Dtype::Q3_K;
        if (s == "q4_k") return brotensor::Dtype::Q4_K;
        if (s == "q5_k") return brotensor::Dtype::Q5_K;
        if (s == "q6_k") return brotensor::Dtype::Q6_K;
        if (s == "q8_k") return brotensor::Dtype::Q8_K;
        bronze::embed::throwTypeError(std::string(label) + ": unknown dtype '" + s + "'");
    }
    bronze::embed::throwTypeError(std::string(label) + ": dtype must be a string or dtype enum");
}

inline const char* dtypeToString(brotensor::Dtype dt) {
    switch (dt) {
        case brotensor::Dtype::FP32: return "fp32";
        case brotensor::Dtype::FP16: return "fp16";
        case brotensor::Dtype::BF16: return "bf16";
        case brotensor::Dtype::INT8: return "int8";
        case brotensor::Dtype::INT32: return "int32";
        case brotensor::Dtype::F64: return "f64";
        case brotensor::Dtype::FP8_E4M3: return "fp8_e4m3";
        case brotensor::Dtype::FP8_E5M2: return "fp8_e5m2";
        case brotensor::Dtype::Q4_0: return "q4_0";
        case brotensor::Dtype::Q4_1: return "q4_1";
        case brotensor::Dtype::Q5_0: return "q5_0";
        case brotensor::Dtype::Q5_1: return "q5_1";
        case brotensor::Dtype::Q8_0: return "q8_0";
        case brotensor::Dtype::Q8_1: return "q8_1";
        case brotensor::Dtype::Q2_K: return "q2_k";
        case brotensor::Dtype::Q3_K: return "q3_k";
        case brotensor::Dtype::Q4_K: return "q4_k";
        case brotensor::Dtype::Q5_K: return "q5_k";
        case brotensor::Dtype::Q6_K: return "q6_k";
        case brotensor::Dtype::Q8_K: return "q8_k";
        default: return "unknown";
    }
}

inline std::string deviceToString(brotensor::Device d) {
    if (d.is_cpu()) return "cpu";
    const char* base = "cpu";
    if (d.is_cuda()) base = "cuda";
    else if (d.is_metal()) base = "metal";
    else if (d.is_vulkan()) base = "vulkan";
    if (d.index == 0) return base;
    return std::string(base) + ":" + std::to_string(d.index);
}

inline brotensor::Device parseDeviceValue(bronze::Value v,
                                          brotensor::Device def,
                                          const char* label = "tensor") {
    if (bronze::embed::isUndefined(v) || bronze::embed::isNull(v)) return def;
    if (!bronze::embed::isString(v)) {
        bronze::embed::throwTypeError(std::string(label) + ": device must be a string");
    }
    std::string s = bronze::embed::toUtf8(v);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    if (s.empty() || s == "default") return brotensor::default_device();
    int idx = 0;
    std::string head = s;
    const std::size_t colon = s.find(':');
    if (colon != std::string::npos) {
        head = s.substr(0, colon);
        const std::string tail = s.substr(colon + 1);
        if (tail.empty()) {
            bronze::embed::throwRangeError(std::string(label) + ": invalid device '" + s + "'");
        }
        for (char c : tail) {
            if (c < '0' || c > '9') {
                bronze::embed::throwRangeError(std::string(label) + ": invalid device index in '" + s + "'");
            }
        }
        try {
            idx = std::stoi(tail);
        } catch (...) {
            bronze::embed::throwRangeError(std::string(label) + ": device index out of range in '" + s + "'");
        }
    }
    if (head == "cpu") return brotensor::Device::cpu();
    if (head == "cuda") return brotensor::Device::cuda(idx);
    if (head == "vulkan" || head == "vk") return brotensor::Device::vulkan(idx);
    if (head == "metal") return brotensor::Device::metal(idx);
    bronze::embed::throwTypeError(std::string(label) + ": unknown device '" + s + "'");
}

inline uint64_t readSeedValue(bronze::Value v, uint64_t def, const char* label = "rand") {
    if (bronze::embed::isUndefined(v) || bronze::embed::isNull(v)) return def;
    if (bronze::embed::isBigInt(v)) return bronze::embed::toUint64(v);
    if (bronze::embed::isNumber(v)) {
        double d = bronze::embed::toDouble(v);
        if (!std::isfinite(d)) {
            bronze::embed::throwRangeError(std::string(label) + ": seed must be finite");
        }
        // Bound before integer cast to avoid float-cast-overflow UB.
        constexpr double kMaxU64 = 18446744073709551616.0;  // 2^64
        constexpr double kMinI64 = -9223372036854775808.0;  // -2^63
        if (d >= 0.0) {
            if (d >= kMaxU64) {
                bronze::embed::throwRangeError(std::string(label) + ": seed out of uint64 range");
            }
            return static_cast<uint64_t>(d);
        }
        if (d < kMinI64) {
            bronze::embed::throwRangeError(std::string(label) + ": seed out of int64 range");
        }
        return static_cast<uint64_t>(static_cast<int64_t>(d));
    }
    bronze::embed::throwTypeError(std::string(label) + ": seed must be a number or BigInt");
}

inline void readTensorArrayVal(bronze::Value v, std::vector<brotensor::Tensor*>& out,
                               const char* label = "op",
                               std::vector<bronze::embed::Persistent>* roots = nullptr) {
    out.clear();
    if (roots) roots->clear();
    if (!bronze::embed::isObject(v)) {
        bronze::embed::throwTypeError(std::string(label) + ": expected array of GpuTensor");
    }
    bronze::embed::Persistent arrP(v);
    bronze::Value lenVal = bronze::embed::getProperty(arrP.get(), "length");
    if (!bronze::embed::isNumber(lenVal)) {
        bronze::embed::throwTypeError(std::string(label) + ": expected array of GpuTensor");
    }
    double lenD = bronze::embed::toDouble(lenVal);
    if (!std::isfinite(lenD) || lenD < 0.0 || lenD > 4294967295.0) {
        bronze::embed::throwRangeError(std::string(label) + ": invalid array length");
    }
    constexpr uint32_t kMaxTensorArray = 1u << 20;
    uint32_t n = static_cast<uint32_t>(lenD);
    if (n > kMaxTensorArray) {
        bronze::embed::throwRangeError(std::string(label) + ": array length exceeds limit");
    }
    const size_t initialCap = std::min<size_t>(n, 4096);
    out.reserve(initialCap);
    std::vector<bronze::embed::Persistent> localRoots;
    auto& rootVec = roots ? *roots : localRoots;
    rootVec.reserve(initialCap);
    for (uint32_t i = 0; i < n; ++i) {
        bronze::Value elem = bronze::embed::getElement(arrP.get(), i);
        rootVec.emplace_back(elem);
        out.push_back(requireTensor(rootVec.back().get(), label, "array element"));
    }
}

// ---- input-size & contract validation --------------------------------------

inline bool need(const char* label, std::initializer_list<const void*> ptrs) {
    for (const void* p : ptrs) {
        if (!p) {
            bronze::embed::throwTypeError(std::string(label) + ": GpuTensor argument missing");
        }
    }
    return true;
}

inline bool needElems(const char* label, const char* name,
                      const brotensor::Tensor* t, int64_t n) {
    if (!t) {
        bronze::embed::throwTypeError(std::string(label) + ": " + name + " must be a GpuTensor");
    }
    if (n < 0) {
        setError(std::string(label) + ": negative dimension for " + name);
    }
    if (static_cast<int64_t>(t->size()) < n || (n > 0 && t->data == nullptr)) {
        setError(std::string(label) + ": " + name + " holds " + std::to_string(t->size()) +
                 " elements, the dims need " + std::to_string(n));
    }
    return true;
}

inline bool needSameSize(const char* label, const char* name,
                         const brotensor::Tensor* t, const brotensor::Tensor* ref) {
    if (!t || !ref) {
        bronze::embed::throwTypeError(std::string(label) + ": " + name + " must be a GpuTensor");
    }
    if (t->size() != ref->size()) {
        setError(std::string(label) + ": " + name + " has " + std::to_string(t->size()) +
                 " elements, expected " + std::to_string(ref->size()));
    }
    return true;
}

inline bool needSameDtype(const char* label, const char* name,
                          const brotensor::Tensor* t, const brotensor::Tensor* ref) {
    if (!t || !ref) {
        bronze::embed::throwTypeError(std::string(label) + ": " + name + " must be a GpuTensor");
    }
    if (t->dtype != ref->dtype) {
        setError(std::string(label) + ": " + name + " is " + dtypeToString(t->dtype) +
                 ", expected " + dtypeToString(ref->dtype));
    }
    return true;
}

inline int64_t elems(std::initializer_list<int64_t> dims) {
    for (int64_t d : dims) {
        if (d < 0) return -1;
    }
    for (int64_t d : dims) {
        if (d == 0) return 0;
    }
    int64_t n = 1;
    for (int64_t d : dims) {
        if (n > std::numeric_limits<int64_t>::max() / d) {
            return std::numeric_limits<int64_t>::max();
        }
        n *= d;
    }
    return n;
}

inline bool needPair(const char* label, const char* name,
                     const brotensor::Tensor* t, const brotensor::Tensor* ref) {
    return needSameSize(label, name, t, ref) && needSameDtype(label, name, t, ref);
}

inline bool needPositive(const char* label, std::initializer_list<int64_t> vals) {
    for (int64_t v : vals) {
        if (v <= 0) {
            setError(std::string(label) + ": kernel/stride/dilation/group/head counts must be positive");
        }
    }
    return true;
}

inline bool needNonNegative(const char* label, std::initializer_list<int64_t> vals) {
    for (int64_t v : vals) {
        if (v < 0) {
            setError(std::string(label) + ": dims, paddings and offsets must be non-negative");
        }
    }
    return true;
}

inline bool convGeom2d(const char* label, int64_t C_in, int64_t C_out, int64_t H, int64_t W,
                       int64_t kH, int64_t kW, int64_t sH, int64_t sW,
                       int64_t pH, int64_t pW, int64_t dH, int64_t dW, int64_t groups,
                       int64_t& H_out, int64_t& W_out) {
    if (!needPositive(label, {kH, kW, sH, sW, dH, dW, groups})) return false;
    if (!needNonNegative(label, {C_in, C_out, H, W, pH, pW})) return false;
    if (C_in % groups != 0 || C_out % groups != 0) {
        setError(std::string(label) + ": groups must divide C_in and C_out");
    }
    const int64_t spanH = H + 2 * pH - dH * (kH - 1) - 1;
    const int64_t spanW = W + 2 * pW - dW * (kW - 1) - 1;
    H_out = spanH < 0 ? 0 : spanH / sH + 1;
    W_out = spanW < 0 ? 0 : spanW / sW + 1;
    return true;
}

struct Operand {
    const char* name;
    const brotensor::Tensor* t;
    int64_t n;
};

inline bool needOperands(const char* label, const brotensor::Tensor* ref,
                         std::initializer_list<Operand> ops) {
    for (const Operand& o : ops) {
        if (!o.t) continue;
        if (!needElems(label, o.name, o.t, o.n)) return false;
        if (ref && !needSameDtype(label, o.name, o.t, ref)) return false;
    }
    return true;
}

inline bool needMask(const char* label, const brotensor::Tensor* mt, int64_t n,
                     const char* name = "mask") {
    if (!mt) return true;
    if (!needElems(label, name, mt, n)) return false;
    if (mt->dtype != brotensor::Dtype::FP32) {
        setError(std::string(label) + ": " + name + " must be FP32");
    }
    return true;
}

inline bool needHeads(const char* label, int64_t D, int64_t numHeads) {
    if (!needPositive(label, {numHeads})) return false;
    if (D % numHeads != 0) {
        setError(std::string(label) + ": numHeads (" + std::to_string(numHeads) +
                 ") must divide D (" + std::to_string(D) + ")");
    }
    return true;
}

// ---- file path resolution & access gate ------------------------------------

std::string resolvePath(const std::string& path);

// Resolves `path` into `resolved` and checks the host's access gate; throws
// an EACCES Error via bronze::embed::throwAccessError when refused.
std::string gatedPath(const char* path, bool write);

// ---- modular installers ----------------------------------------------------

void installTensorCore(bronze::Value ns);
void installTensorOps(bronze::Value ns);
void installTensorNn(bronze::Value ns);
void installTensorAttention(bronze::Value ns);
void installTensorSafetensors(bronze::Value ns);
void installTensorBatched(bronze::Value ns);
void installTensorAttn2(bronze::Value ns);
void installTensorAudio(bronze::Value ns);
void installTensorAudioB(bronze::Value ns);
void installTensorConv(bronze::Value ns);
void installTensorInt8(bronze::Value ns);
void installTensorMisc(bronze::Value ns);
void installTensorExtra(bronze::Value ns);
void installTensorExtraNn(bronze::Value ns);
void installTensorExtraConv(bronze::Value ns);
void installTensorGguf(bronze::Value ns);
void installTensorOpsExt(bronze::Value ns);

} // namespace brotensor::api
