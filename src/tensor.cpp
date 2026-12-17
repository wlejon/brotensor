// brotensor::Tensor implementation.
//
// All allocation, freeing, and inter-device memory traffic routes through the
// backend AllocVTable obtained from detail::alloc_for(device). The Tensor type
// itself is backend-agnostic; CUDA/Metal/CPU specifics live entirely behind
// the vtable indirection.

#include <brotensor/tensor.h>
#include <brotensor/runtime.h>
#include <brotensor/detail/dispatch.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace brotensor {

// ─── env-gated weight-load profiler (BROTENSOR_TIME_LOAD=1) ──────────────────
// Attributes GPU weight-upload wall time to allocation vs H2D copy, accumulated
// across every from_host_*_on call and dumped once at process exit. Purely a
// diagnostic; the fast path (flag unset) is a single getenv-cached bool check.
namespace {
struct LoadProf {
    bool                 on = false;
    std::atomic<int64_t> alloc_ns{0};
    std::atomic<int64_t> copy_ns{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<long>    calls{0};
    LoadProf() { on = std::getenv("BROTENSOR_TIME_LOAD") != nullptr; }
    ~LoadProf() {
        const long c = calls.load(std::memory_order_relaxed);
        if (!on || c == 0) return;
        const double b = static_cast<double>(bytes.load(std::memory_order_relaxed));
        const double alloc = static_cast<double>(alloc_ns.load(std::memory_order_relaxed)) * 1e-9;
        const double copy = static_cast<double>(copy_ns.load(std::memory_order_relaxed)) * 1e-9;
        std::fprintf(stderr,
            "[brotensor load] %ld uploads, %.2f GB: alloc %.2f s, h2d %.2f s "
            "(%.2f GB/s copy)\n",
            c, b / 1e9, alloc, copy,
            copy > 0 ? (b / 1e9) / copy : 0.0);
    }
};
LoadProf g_loadprof;
inline bool loadprof_on() { return g_loadprof.on; }
}  // namespace

// ─── dtype + device helpers ────────────────────────────────────────────────

int dtype_size_bytes(Dtype dt) {
    switch (dt) {
        case Dtype::FP32:  return 4;
        case Dtype::FP16:  return 2;
        case Dtype::BF16:  return 2;
        case Dtype::INT8:  return 1;
        case Dtype::FP8_E4M3: return 1;
        case Dtype::FP8_E5M2: return 1;
        case Dtype::INT32: return 4;
        case Dtype::F64:   return 8;
        // Quant dtypes are block-addressed; no per-element size.
        case Dtype::Q4_0: case Dtype::Q4_1:
        case Dtype::Q5_0: case Dtype::Q5_1:
        case Dtype::Q8_0: case Dtype::Q8_1:
        case Dtype::Q2_K: case Dtype::Q3_K:
        case Dtype::Q4_K: case Dtype::Q5_K:
        case Dtype::Q6_K: case Dtype::Q8_K:
            return 0;
    }
    return 0;
}

bool dtype_is_quant(Dtype dt) {
    switch (dt) {
        case Dtype::Q4_0: case Dtype::Q4_1:
        case Dtype::Q5_0: case Dtype::Q5_1:
        case Dtype::Q8_0: case Dtype::Q8_1:
        case Dtype::Q2_K: case Dtype::Q3_K:
        case Dtype::Q4_K: case Dtype::Q5_K:
        case Dtype::Q6_K: case Dtype::Q8_K:
            return true;
        default:
            return false;
    }
}

const char* dtype_name(Dtype dt) {
    switch (dt) {
        case Dtype::FP32:     return "FP32";
        case Dtype::FP16:     return "FP16";
        case Dtype::BF16:     return "BF16";
        case Dtype::INT8:     return "INT8";
        case Dtype::INT32:    return "INT32";
        case Dtype::F64:      return "F64";
        case Dtype::FP8_E4M3: return "FP8_E4M3";
        case Dtype::FP8_E5M2: return "FP8_E5M2";
        case Dtype::Q4_0:     return "Q4_0";
        case Dtype::Q4_1:     return "Q4_1";
        case Dtype::Q5_0:     return "Q5_0";
        case Dtype::Q5_1:     return "Q5_1";
        case Dtype::Q8_0:     return "Q8_0";
        case Dtype::Q8_1:     return "Q8_1";
        case Dtype::Q2_K:     return "Q2_K";
        case Dtype::Q3_K:     return "Q3_K";
        case Dtype::Q4_K:     return "Q4_K";
        case Dtype::Q5_K:     return "Q5_K";
        case Dtype::Q6_K:     return "Q6_K";
        case Dtype::Q8_K:     return "Q8_K";
    }
    return "?";
}

int dtype_block_size(Dtype dt) {
    switch (dt) {
        case Dtype::Q4_0: case Dtype::Q4_1:
        case Dtype::Q5_0: case Dtype::Q5_1:
        case Dtype::Q8_0: case Dtype::Q8_1:
            return 32;
        case Dtype::Q2_K: case Dtype::Q3_K:
        case Dtype::Q4_K: case Dtype::Q5_K:
        case Dtype::Q6_K: case Dtype::Q8_K:
            return 256;
        default:
            return 1;
    }
}

int dtype_block_bytes(Dtype dt) {
    switch (dt) {
        case Dtype::Q4_0: return 18;
        case Dtype::Q4_1: return 20;
        case Dtype::Q5_0: return 22;
        case Dtype::Q5_1: return 24;
        case Dtype::Q8_0: return 34;
        case Dtype::Q8_1: return 36;
        case Dtype::Q2_K: return 82;
        case Dtype::Q3_K: return 110;
        case Dtype::Q4_K: return 144;
        case Dtype::Q5_K: return 176;
        case Dtype::Q6_K: return 210;
        case Dtype::Q8_K: return 292;
        default:          return dtype_size_bytes(dt);
    }
}

std::size_t dtype_storage_bytes(Dtype d, std::int64_t numel) {
    if (numel < 0) {
        throw std::runtime_error("brotensor: dtype_storage_bytes: negative numel");
    }
    const std::uint64_t unumel = static_cast<std::uint64_t>(numel);
    if (unumel > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("brotensor: dtype_storage_bytes: numel overflow");
    }
    if (!dtype_is_quant(d)) {
        const std::size_t elem_bytes = static_cast<std::size_t>(dtype_size_bytes(d));
        const std::size_t n = static_cast<std::size_t>(unumel);
        if (elem_bytes > 0 && n > std::numeric_limits<std::size_t>::max() / elem_bytes) {
            throw std::runtime_error("brotensor: dtype_storage_bytes: byte size overflow");
        }
        return n * elem_bytes;
    }
    const int bs = dtype_block_size(d);
    const int bb = dtype_block_bytes(d);
    if (bs <= 0 || numel % bs != 0) {
        throw std::runtime_error(
            "brotensor: dtype_storage_bytes: numel not a multiple of block size");
    }
    const std::size_t blocks = static_cast<std::size_t>(unumel) / static_cast<std::size_t>(bs);
    const std::size_t block_bytes = static_cast<std::size_t>(bb);
    if (block_bytes > 0 && blocks > std::numeric_limits<std::size_t>::max() / block_bytes) {
        throw std::runtime_error("brotensor: dtype_storage_bytes: byte size overflow");
    }
    return blocks * block_bytes;
}

const Device Device::CPU{DeviceType::CPU, 0};
const Device Device::CUDA{DeviceType::CUDA, 0};
const Device Device::Metal{DeviceType::Metal, 0};
const Device Device::VULKAN{DeviceType::VULKAN, 0};

const char* device_name(Device d) {
    if (d.is_cpu()) return "CPU";
    if (d.is_cuda()) {
        if (d.index == 0) return "CUDA";
        static thread_local char buf[32];
        std::snprintf(buf, sizeof(buf), "CUDA:%d", d.index);
        return buf;
    }
    if (d.is_metal()) {
        if (d.index == 0) return "Metal";
        static thread_local char buf[32];
        std::snprintf(buf, sizeof(buf), "Metal:%d", d.index);
        return buf;
    }
    if (d.is_vulkan()) {
        if (d.index == 0) return "vulkan";
        static thread_local char buf[32];
        std::snprintf(buf, sizeof(buf), "vulkan:%d", d.index);
        return buf;
    }
    return "?";
}

std::string to_string(Device d) {
    return device_name(d);
}

// ─── FP16 ↔ FP32 conversion (host-side IEEE 754 binary16) ──────────────────

uint16_t fp32_to_fp16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN.
        uint16_t out = static_cast<uint16_t>(sign | 0x7C00u);
        if (mant) out |= 0x0200u; // quiet NaN
        return out;
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        // Round to nearest, ties to even, as the normal path and the device's
        // __float2half do (half up made a tie one subnormal ulp off).
        const uint32_t round = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
        uint32_t r = (mant + round) >> shift;
        return static_cast<uint16_t>(sign | r);
    }
    const uint32_t lsb   = (mant >> 13) & 1u;
    const uint32_t round = 0x00001000u + lsb - 1u;
    uint32_t r_mant = (mant + round) >> 13;
    uint32_t r_exp  = static_cast<uint32_t>(exp);
    if (r_mant & 0x400u) {
        r_mant = 0;
        r_exp += 1;
        if (r_exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (r_exp << 10) | r_mant);
}

float fp16_bits_to_fp32(uint16_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            while ((mant & 0x400u) == 0) { mant <<= 1; exp -= 1; }
            mant &= 0x3FFu;
            uint32_t e = (exp + (127 - 15) + 1) & 0xFFu;
            out = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t e = exp + (127 - 15);
        out = sign | (e << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// ─── BF16 ↔ FP32 conversion (host-side bfloat16) ───────────────────────────

uint16_t fp32_to_bf16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    // NaN: keep it a NaN (the rounding add below could otherwise carry a
    // NaN's mantissa into the exponent and produce an infinity).
    if (((x >> 23) & 0xFFu) == 0xFFu && (x & 0x7FFFFFu) != 0) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    // Round to nearest, ties to even: add 0x7FFF + LSB-of-result.
    const uint32_t rounding_bias = 0x7FFFu + ((x >> 16) & 1u);
    x += rounding_bias;
    return static_cast<uint16_t>(x >> 16);
}

float bf16_bits_to_fp32(uint16_t bits) {
    const uint32_t x = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

float fp8_e4m3_bits_to_fp32(uint8_t bits) {
    const int s = bits >> 7, e = (bits >> 3) & 15, m = bits & 7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float mag = e == 0 ? std::ldexp(static_cast<float>(m), -9)   // m/8 * 2^-6
                             : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -mag : mag;
}

uint8_t fp32_to_fp8_e4m3_bits(float v) {
    if (std::isnan(v)) return 0x7f;
    const uint8_t sign = std::signbit(v) ? 0x80 : 0x00;
    const float a = std::fabs(v);
    if (a >= 448.0f) return sign | 0x7e;
    // Magnitude codes 0..126 ascend with their value: binary search the
    // bracket, then round to the nearer, ties to the even code.
    int lo = 0, hi = 126;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (fp8_e4m3_bits_to_fp32(static_cast<uint8_t>(mid)) <= a) lo = mid;
        else hi = mid;
    }
    const float dl = a - fp8_e4m3_bits_to_fp32(static_cast<uint8_t>(lo));
    const float dh = fp8_e4m3_bits_to_fp32(static_cast<uint8_t>(hi)) - a;
    const int code = dl < dh ? lo : dh < dl ? hi : ((lo & 1) ? hi : lo);
    return sign | static_cast<uint8_t>(code);
}

// ─── internal helpers ──────────────────────────────────────────────────────

namespace {

[[noreturn]] void throw_msg(const std::string& m) {
    throw std::runtime_error(m);
}

void check_host(const Tensor& t, const char* who) {
    if (t.device != Device::CPU) {
        std::string m = "brotensor: ";
        m += who;
        m += ": tensor is on ";
        m += device_name(t.device);
        m += ", not CPU";
        throw_msg(m);
    }
}

// Guard against negative dimensions before they are cast to std::size_t in
// bytes() — an unchecked (size_t)(-1) underflows to an astronomical count
// that sails past the bytes==0 short-circuits and reaches backend_alloc.
void check_dims(int r, int c, const char* who) {
    if (r < 0 || c < 0) {
        std::string m = "brotensor: ";
        m += who;
        m += ": negative dimension";
        throw_msg(m);
    }
}

void check_quant_cols(Dtype dt, int c, const char* who) {
    if (!dtype_is_quant(dt) || c <= 0) return;
    const int bs = dtype_block_size(dt);
    if (c % bs != 0) {
        std::string m = "brotensor: ";
        m += who;
        m += ": ";
        m += dtype_name(dt);
        m += " cols (";
        m += std::to_string(c);
        m += ") is not a multiple of block size (";
        m += std::to_string(bs);
        m += ")";
        throw_msg(m);
    }
}

void check_dtype(const Tensor& t, Dtype expected, const char* who) {
    if (t.dtype != expected) {
        std::string m = "brotensor: ";
        m += who;
        m += ": dtype mismatch";
        throw_msg(m);
    }
}

} // namespace

namespace detail {
void note_tensor_alloc(Device d, std::size_t bytes);
void note_tensor_free(Device d, std::size_t bytes);
}

namespace {
// Allocation accounting. Two relaxed atomics on a path that is already an
// allocator call, so the cost is nil; see AllocStats in tensor.h for why the
// counters exist at all.
std::atomic<std::uint64_t> g_alloc_count{0};
std::atomic<std::uint64_t> g_alloc_bytes{0};

void* backend_alloc(Device d, std::size_t bytes) {
    if (bytes == 0) return nullptr;
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    void* p = detail::alloc_for(d).alloc(bytes, d.index);
    if (p) detail::note_tensor_alloc(d, bytes);
    return p;
}

void backend_free(Device d, void* p) {
    if (!p) return;
    detail::alloc_for(d).free(p, d.index);
}

void backend_zero(Device d, void* p, std::size_t bytes) {
    if (bytes == 0 || !p) return;
    detail::alloc_for(d).memset_zero(p, bytes, d.index);
}

} // namespace

// ─── jit symbolic-tensor tracking ──────────────────────────────────────────

namespace detail {
// Null until brotensor::jit starts a trace. See tensor.h.
std::atomic<JitSlotRetargetHook> jit_slot_retarget{nullptr};
std::atomic<JitClampInplaceHook> jit_clamp_inplace_hook{nullptr};
std::atomic<JitCastOutHook>      jit_cast_out_hook{nullptr};
}  // namespace detail

namespace {

// Tensor is 48 bytes on a 64-bit build. The only hole in the 40-byte layout
// it had before `jit_slot` was the three bytes after `owns_`, which a
// four-byte field cannot use, so the tag cost one alignment word. Pinned so a
// future field lands by decision rather than by accident.
static_assert(sizeof(void*) != 8 || sizeof(Tensor) == 48,
              "brotensor::Tensor layout changed unexpectedly");

[[noreturn]] void throw_symbolic(const char* who) {
    std::string m = "brotensor: ";
    m += who;
    m += ": this Tensor is a traced intermediate, not a tensor. It stands for "
         "a node of the trace being recorded between begin_trace() and "
         "end_trace(), owns no memory, and has no contents to read or copy — "
         "two Tensors cannot both become the one buffer end_trace() allocates "
         "for it. Use it in the expression, move it, or store() it into a "
         "buffer you already own.";
    throw std::runtime_error(m);
}

inline void check_not_symbolic(const Tensor& t, const char* who) {
    if (t.jit_slot >= 0) throw_symbolic(who);
}

}  // namespace

// ─── Tensor lifetime ───────────────────────────────────────────────────────

Tensor::~Tensor() {
    if (jit_slot >= 0) {
        if (auto fn = detail::jit_slot_retarget.load(std::memory_order_acquire)) {
            fn(jit_slot, this, nullptr);
        }
    }
    release_();
}

void Tensor::release_() {
    if (owns_ && data) {
        // alloc_for can throw if the backend was somehow un-registered between
        // alloc and free; let it propagate — better than leaking a different
        // backend's pointer.
        detail::note_tensor_free(device, cap_bytes_);
        backend_free(device, data);
    }
    data = nullptr;
    owns_ = false;
    cap_bytes_ = 0;
}

// Move: a symbolic traced intermediate moves like any other tensor, and the
// jit's slot -> Tensor* table is retargeted onto the new object so end_trace()
// still knows where the caller is holding that value.
Tensor::Tensor(Tensor&& o) noexcept
    : data(o.data), rows(o.rows), cols(o.cols),
      dtype(o.dtype), device(o.device), jit_slot(o.jit_slot), owns_(o.owns_),
      cap_bytes_(o.cap_bytes_) {
    o.data = nullptr;
    o.rows = 0;
    o.cols = 0;
    o.owns_ = false;
    o.cap_bytes_ = 0;
    if (jit_slot >= 0) {
        o.jit_slot = -1;
        if (auto fn = detail::jit_slot_retarget.load(std::memory_order_acquire)) {
            fn(jit_slot, &o, this);
        }
    }
}

Tensor& Tensor::operator=(Tensor&& o) noexcept {
    if (this != &o) {
        if (jit_slot >= 0) {
            if (auto fn = detail::jit_slot_retarget.load(std::memory_order_acquire)) {
                fn(jit_slot, this, nullptr);
            }
        }
        jit_slot = -1;
        release_();
        data   = o.data;
        rows    = o.rows;
        cols    = o.cols;
        dtype   = o.dtype;
        device  = o.device;
        owns_   = o.owns_;
        cap_bytes_ = o.cap_bytes_;
        o.data = nullptr;
        o.rows  = 0;
        o.cols  = 0;
        o.owns_ = false;
        o.cap_bytes_ = 0;
        if (o.jit_slot >= 0) {
            jit_slot = o.jit_slot;
            o.jit_slot = -1;
            if (auto fn = detail::jit_slot_retarget.load(std::memory_order_acquire)) {
                fn(jit_slot, &o, this);
            }
        }
    }
    return *this;
}

// Copy ctor / assignment: device-aware deep copy via clone(). Implemented in
// terms of the move assignment so all the ownership bookkeeping lives in one
// place. A symbolic traced intermediate has no contents to copy and cannot be
// owned twice, so copying one is rejected rather than silently producing an
// empty tensor.
Tensor::Tensor(const Tensor& o) {
    check_not_symbolic(o, "copy");
    *this = o.clone();
}

Tensor& Tensor::operator=(const Tensor& o) {
    if (this != &o) {
        check_not_symbolic(o, "copy");
        *this = o.clone();
    }
    return *this;
}

std::size_t Tensor::bytes() const {
    check_dims(rows, cols, "bytes");
    if (rows > 0 && cols > 0) {
        check_quant_cols(dtype, cols, "Tensor::bytes");
    }
    return dtype_storage_bytes(
        dtype,
        static_cast<std::int64_t>(rows) * static_cast<std::int64_t>(cols));
}

std::size_t Tensor::row_bytes() const {
    check_dims(rows, cols, "row_bytes");
    check_quant_cols(dtype, cols, "Tensor::row_bytes");
    return dtype_storage_bytes(dtype, static_cast<std::int64_t>(cols));
}

// ─── Factories ─────────────────────────────────────────────────────────────

Tensor Tensor::empty_on(Device d, int r, int c, Dtype dt) {
    check_dims(r, c, "empty_on");
    check_quant_cols(dt, c, "Tensor::empty_on");
    d = detail::resolve_device_alias(d);
    Tensor t;
    t.device = d;
    t.dtype  = dt;
    t.rows   = r;
    t.cols   = c;
    t.data  = backend_alloc(d, t.bytes());
    t.owns_  = (t.data != nullptr);
    t.cap_bytes_ = t.owns_ ? t.bytes() : 0;
    return t;
}

Tensor Tensor::zeros_on(Device d, int r, int c, Dtype dt) {
    Tensor t = empty_on(d, r, c, dt);
    backend_zero(d, t.data, t.bytes());
    return t;
}

Tensor Tensor::empty(int r, int c, Dtype dt) {
    return empty_on(default_device(), r, c, dt);
}

Tensor Tensor::zeros(int r, int c, Dtype dt) {
    return zeros_on(default_device(), r, c, dt);
}

namespace {
// Shared upload core for from_host_*_on. When BROTENSOR_TIME_LOAD is set it
// attributes host wall time to the empty_on (alloc enqueue) and the H2D copy.
Tensor from_host_typed(Device d, const void* src, int r, int c, Dtype dt) {
    using clock = std::chrono::steady_clock;
    const bool prof = loadprof_on() && d != Device::CPU;
    auto t0 = clock::now();
    Tensor t = Tensor::empty_on(d, r, c, dt);
    const std::size_t n = t.bytes();
    if (n == 0) return t;
    if (!src) throw_msg("brotensor: from_host: null source pointer for non-empty tensor");
    auto t1 = clock::now();
    if (d == Device::CPU) {
        std::memcpy(t.data, src, n);
    } else {
        detail::alloc_for(d).memcpy_h2d(t.data, src, n, d.index);
    }
    if (prof) {
        auto t2 = clock::now();
        g_loadprof.alloc_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
            std::memory_order_relaxed);
        g_loadprof.copy_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count(),
            std::memory_order_relaxed);
        g_loadprof.bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        g_loadprof.calls.fetch_add(1, std::memory_order_relaxed);
    }
    return t;
}
}  // namespace

Tensor Tensor::from_host_on(Device d, const float* src, int r, int c) {
    return from_host_typed(d, src, r, c, Dtype::FP32);
}

Tensor Tensor::from_host_fp16_on(Device d, const uint16_t* src, int r, int c) {
    return from_host_typed(d, src, r, c, Dtype::FP16);
}

Tensor Tensor::from_host_bf16_on(Device d, const uint16_t* src, int r, int c) {
    return from_host_typed(d, src, r, c, Dtype::BF16);
}

Tensor Tensor::from_host_int8_on(Device d, const int8_t* src, int r, int c) {
    Tensor t = empty_on(d, r, c, Dtype::INT8);
    const std::size_t n = t.bytes();
    if (n == 0) return t;
    if (!src) throw_msg("brotensor: from_host_int8_on: null source pointer for non-empty tensor");
    if (d == Device::CPU) {
        std::memcpy(t.data, src, n);
    } else {
        detail::alloc_for(d).memcpy_h2d(t.data, src, n, d.index);
    }
    return t;
}

Tensor Tensor::from_raw_bytes_on(Device target, const void* src, int r, int c,
                                  Dtype dt, std::size_t nbytes) {
    Tensor t = empty_on(target, r, c, dt);
    if (t.bytes() != nbytes) {
        throw std::runtime_error(
            "brotensor: from_raw_bytes_on: nbytes does not match tensor size");
    }
    if (nbytes == 0) return t;
    if (!src) throw_msg("brotensor: from_raw_bytes_on: null source pointer for non-empty tensor");
    if (target == Device::CPU) {
        std::memcpy(t.data, src, nbytes);
    } else {
        detail::alloc_for(target).memcpy_h2d(t.data, src, nbytes, target.index);
    }
    return t;
}

Tensor Tensor::from_host(const float* src, int r, int c) {
    return from_host_on(default_device(), src, r, c);
}

Tensor Tensor::from_host_fp16(const uint16_t* src, int r, int c) {
    return from_host_fp16_on(default_device(), src, r, c);
}

Tensor Tensor::from_host_bf16(const uint16_t* src, int r, int c) {
    return from_host_bf16_on(default_device(), src, r, c);
}

Tensor Tensor::from_host_int8(const int8_t* src, int r, int c) {
    return from_host_int8_on(default_device(), src, r, c);
}

Tensor Tensor::view(Device d, void* data, int r, int c, Dtype dt) {
    check_dims(r, c, "view");
    check_quant_cols(dt, c, "Tensor::view");
    if (r > 0 && c > 0 && data == nullptr) {
        throw_msg("brotensor: view: null data pointer for non-empty view");
    }
    d = detail::resolve_device_alias(d);
    Tensor t;
    t.device = d;
    t.dtype  = dt;
    t.rows   = r;
    t.cols   = c;
    t.data  = data;
    t.owns_  = false;
    return t;
}

// ─── Migration ─────────────────────────────────────────────────────────────

Tensor Tensor::clone() const {
    check_not_symbolic(*this, "clone");
    Tensor t = empty_on(device, rows, cols, dtype);
    const std::size_t n = bytes();
    if (n == 0 || !data) return t;
    if (device == Device::CPU) {
        std::memcpy(t.data, data, n);
    } else {
        detail::alloc_for(device).memcpy_d2d(t.data, data, n, device.index);
    }
    return t;
}

Tensor Tensor::to(Device target) const {
    check_not_symbolic(*this, "to");
    if (target == device) return clone();
    Tensor t = empty_on(target, rows, cols, dtype);
    const std::size_t n = bytes();
    if (n == 0 || !data) return t;

    if (device.is_cpu()) {
        // CPU → GPU.
        detail::alloc_for(target).memcpy_h2d(t.data, data, n, target.index);
    } else if (target.is_cpu()) {
        // GPU → CPU.
        detail::alloc_for(device).memcpy_d2h(t.data, data, n, device.index);
    } else if (device.type == target.type) {
        // Direct peer copy between two GPUs of one backend (CUDA or Vulkan;
        // Metal has a single device and never gets here).
        auto peer_fn = detail::alloc_for(target).memcpy_peer;
        if (peer_fn) {
            peer_fn(t.data, target.index, data, device.index, n);
        } else {
            std::unique_ptr<unsigned char[]> staging(new unsigned char[n]);
            detail::alloc_for(device).memcpy_d2h(staging.get(), data, n, device.index);
            detail::alloc_for(target).memcpy_h2d(t.data, staging.get(), n, target.index);
        }
    } else {
        // GPU → different GPU backend. Bounce through host.
        std::unique_ptr<unsigned char[]> staging(new unsigned char[n]);
        detail::alloc_for(device).memcpy_d2h(staging.get(), data, n, device.index);
        detail::alloc_for(target).memcpy_h2d(t.data, staging.get(), n, target.index);
    }
    return t;
}

// ─── Mutators ──────────────────────────────────────────────────────────────

void Tensor::zero() {
    backend_zero(device, data, bytes());
}

void Tensor::resize(int r, int c, Dtype dt) {
    check_not_symbolic(*this, "resize");
    check_dims(r, c, "resize");
    check_quant_cols(dt, c, "Tensor::resize");
    if (r == rows && c == cols && dt == dtype && data != nullptr) return;
    const std::size_t new_bytes = dtype_storage_bytes(
        dt,
        static_cast<std::int64_t>(r) * static_cast<std::int64_t>(c));
    // A non-owning view over real storage cannot be reshaped: reallocating
    // would silently allocate fresh owned memory and sever the view, leaving
    // callers with a tensor that no longer aliases what they passed to
    // view(). Reject it explicitly rather than converting it in place.
    // (A default-constructed / released tensor — owns_ == false but
    // data == nullptr — is not a view and resizes normally.)
    if (!owns_ && data != nullptr) {
        throw_msg("brotensor: resize: cannot reshape a non-owning view; "
                  "allocate a fresh tensor or re-view() with the new shape");
    }
    // Keep the existing storage whenever the new shape fits — the buffer
    // stabilises at its high-water mark and its device pointer stays put
    // (required when the op sequence using it is CUDA-graph captured).
    if (new_bytes > cap_bytes_ || !owns_) {
        release_();
        rows = 0;
        cols = 0;
        device = detail::resolve_device_alias(device);
        data = backend_alloc(device, new_bytes);
        owns_ = (data != nullptr);
        cap_bytes_ = owns_ ? new_bytes : 0;
    }
    rows  = r;
    cols  = c;
    dtype = dt;
}

// ─── Host accessors ────────────────────────────────────────────────────────

float* Tensor::host_f32_mut() {
    check_host(*this, "host_f32_mut");
    check_dtype(*this, Dtype::FP32, "host_f32_mut");
    return static_cast<float*>(data);
}
const float* Tensor::host_f32() const {
    check_host(*this, "host_f32");
    check_dtype(*this, Dtype::FP32, "host_f32");
    return static_cast<const float*>(data);
}

uint16_t* Tensor::host_fp16_mut() {
    check_host(*this, "host_fp16_mut");
    check_dtype(*this, Dtype::FP16, "host_fp16_mut");
    return static_cast<uint16_t*>(data);
}
const uint16_t* Tensor::host_fp16() const {
    check_host(*this, "host_fp16");
    check_dtype(*this, Dtype::FP16, "host_fp16");
    return static_cast<const uint16_t*>(data);
}

uint16_t* Tensor::host_bf16_mut() {
    check_host(*this, "host_bf16_mut");
    check_dtype(*this, Dtype::BF16, "host_bf16_mut");
    return static_cast<uint16_t*>(data);
}
const uint16_t* Tensor::host_bf16() const {
    check_host(*this, "host_bf16");
    check_dtype(*this, Dtype::BF16, "host_bf16");
    return static_cast<const uint16_t*>(data);
}

void* Tensor::host_raw_mut() {
    check_host(*this, "host_raw_mut");
    return data;
}
const void* Tensor::host_raw() const {
    check_host(*this, "host_raw");
    return data;
}

float& Tensor::at(int r, int c) {
    check_not_symbolic(*this, "at");
    check_host(*this, "at");
    check_dtype(*this, Dtype::FP32, "at");
    if (r < 0 || r >= rows || c < 0 || c >= cols || !data) {
        throw_msg("brotensor: at: index out of range");
    }
    return static_cast<float*>(data)[static_cast<std::size_t>(r) * cols + c];
}

float Tensor::at(int r, int c) const {
    check_not_symbolic(*this, "at");
    check_host(*this, "at");
    check_dtype(*this, Dtype::FP32, "at");
    if (r < 0 || r >= rows || c < 0 || c >= cols || !data) {
        throw_msg("brotensor: at: index out of range");
    }
    return static_cast<const float*>(data)[static_cast<std::size_t>(r) * cols + c];
}

// ─── Host roundtrip ────────────────────────────────────────────────────────

std::vector<float> Tensor::to_host_vector() const {
    check_not_symbolic(*this, "to_host_vector");
    if (dtype != Dtype::FP32) {
        throw_msg("brotensor: to_host_vector: dtype not FP32");
    }
    const std::size_t n = bytes();
    std::vector<float> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    if (n == 0) return out;
    if (!data) throw_msg("brotensor: to_host_vector: null data pointer");
    if (device.is_cpu()) {
        std::memcpy(out.data(), data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(out.data(), data, n, device.index);
    }
    return out;
}

std::vector<uint16_t> Tensor::to_host_vector_fp16() const {
    check_not_symbolic(*this, "to_host_vector_fp16");
    if (dtype != Dtype::FP16) {
        throw_msg("brotensor: to_host_vector_fp16: dtype not FP16");
    }
    const std::size_t n = bytes();
    std::vector<uint16_t> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    if (n == 0) return out;
    if (!data) throw_msg("brotensor: to_host_vector_fp16: null data pointer");
    if (device.is_cpu()) {
        std::memcpy(out.data(), data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(out.data(), data, n, device.index);
    }
    return out;
}

std::vector<uint16_t> Tensor::to_host_vector_bf16() const {
    check_not_symbolic(*this, "to_host_vector_bf16");
    if (dtype != Dtype::BF16) {
        throw_msg("brotensor: to_host_vector_bf16: dtype not BF16");
    }
    const std::size_t n = bytes();
    std::vector<uint16_t> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    if (n == 0) return out;
    if (!data) throw_msg("brotensor: to_host_vector_bf16: null data pointer");
    if (device.is_cpu()) {
        std::memcpy(out.data(), data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(out.data(), data, n, device.index);
    }
    return out;
}

void Tensor::copy_to_host(float* dst) const {
    check_not_symbolic(*this, "copy_to_host");
    if (dtype != Dtype::FP32) {
        throw_msg("brotensor: copy_to_host: dtype not FP32");
    }
    const std::size_t n = bytes();
    if (n == 0) return;
    if (!dst || !data) throw_msg("brotensor: copy_to_host: null pointer");
    if (device.is_cpu()) {
        std::memcpy(dst, data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(dst, data, n, device.index);
    }
}

void Tensor::copy_to_host_fp16(uint16_t* dst) const {
    check_not_symbolic(*this, "copy_to_host_fp16");
    if (dtype != Dtype::FP16) {
        throw_msg("brotensor: copy_to_host_fp16: dtype not FP16");
    }
    const std::size_t n = bytes();
    if (n == 0) return;
    if (!dst || !data) throw_msg("brotensor: copy_to_host_fp16: null pointer");
    if (device.is_cpu()) {
        std::memcpy(dst, data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(dst, data, n, device.index);
    }
}

void Tensor::copy_to_host_bf16(uint16_t* dst) const {
    check_not_symbolic(*this, "copy_to_host_bf16");
    if (dtype != Dtype::BF16) {
        throw_msg("brotensor: copy_to_host_bf16: dtype not BF16");
    }
    const std::size_t n = bytes();
    if (n == 0) return;
    if (!dst || !data) throw_msg("brotensor: copy_to_host_bf16: null pointer");
    if (device.is_cpu()) {
        std::memcpy(dst, data, n);
    } else {
        detail::alloc_for(device).memcpy_d2h(dst, data, n, device.index);
    }
}

void Tensor::copy_from_host_raw(const void* src, std::size_t nbytes) {
    check_not_symbolic(*this, "copy_from_host_raw");
    if (nbytes > bytes()) {
        throw_msg("brotensor: copy_from_host_raw: nbytes exceeds the tensor's size");
    }
    if (nbytes == 0) return;
    if (!src || !data) throw_msg("brotensor: copy_from_host_raw: null pointer");
    if (device.is_cpu()) {
        std::memcpy(data, src, nbytes);
    } else {
        detail::alloc_for(device).memcpy_h2d(data, src, nbytes, device.index);
    }
}

void Tensor::copy_to_host_raw(void* dst, std::size_t nbytes) const {
    check_not_symbolic(*this, "copy_to_host_raw");
    if (nbytes > bytes()) {
        throw_msg("brotensor: copy_to_host_raw: nbytes exceeds the tensor's size");
    }
    if (nbytes == 0) return;
    if (!dst || !data) throw_msg("brotensor: copy_to_host_raw: null pointer");
    if (device.is_cpu()) {
        std::memcpy(dst, data, nbytes);
    } else {
        detail::alloc_for(device).memcpy_d2h(dst, data, nbytes, device.index);
    }
}

// ─── Allocation accounting ─────────────────────────────────────────────────

AllocStats alloc_stats() {
    AllocStats s;
    s.count = g_alloc_count.load(std::memory_order_relaxed);
    s.bytes = g_alloc_bytes.load(std::memory_order_relaxed);
    return s;
}

} // namespace brotensor
