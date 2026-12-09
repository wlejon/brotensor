#pragma once

// Host-side helpers the src/gpu ops share: errors in the library's format,
// dtype and size checks, output resizing, and the launch shorthand.

#include "launch.h"
#include "../vulkan/shaders/op_codes.h"

#include <brotensor/tensor.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace brotensor::gpu {

[[noreturn]] inline void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

inline bool is_float(Dtype dt) {
    return dt == Dtype::FP32 || dt == Dtype::FP16 || dt == Dtype::BF16;
}

inline void require_fp(Dtype dt, const char* op) {
    if (!is_float(dt)) fail(op, "unsupported dtype (expected FP32/FP16/BF16)");
}

inline std::uint32_t u32(long long v, const char* op) {
    if (v < 0 || v > 0x7fffffffLL) fail(op, "dimension out of range");
    return static_cast<std::uint32_t>(v);
}

inline std::uint32_t count32(const Tensor& t, const char* op) {
    const long long n = t.size();
    if (n < 0 || n > static_cast<long long>((std::numeric_limits<std::uint32_t>::max)())) {
        fail(op, "tensor too large for 32-bit index");
    }
    return static_cast<std::uint32_t>(n);
}

// Resizes t to (r, c) of dt unless it already is.
inline void ensure(Tensor& t, int r, int c, Dtype dt) {
    if (t.rows != r || t.cols != c || t.dtype != dt) t.resize(r, c, dt);
}

inline std::uint64_t addr(const Tensor& t) { return addr(t.data); }
inline std::uint64_t addr(const Tensor* t) { return t ? addr(t->data) : 0u; }
inline const void* data(const Tensor* t) { return t ? t->data : nullptr; }

inline std::uint8_t lanes8(int lanes) { return static_cast<std::uint8_t>(lanes); }

// A 1-D launch of key on dev over gx workgroups.
inline Launch launch_1d(const char* op, Device dev, const kernels::MirKey& key, std::uint32_t gx,
                        double bytes = 0.0) {
    Launch l;
    l.op = op;
    l.dev = dev;
    l.key = key;
    l.grid.x = gx;
    l.bytes = bytes;
    return l;
}

// Launches a kernel whose parameters are its pointers, then its 32-bit ints,
// then its floats (the Misc / Vision / Audio kernel families).
void launch_args(const Launch& l, std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
                 std::initializer_list<float> flts = {});

// Copies n bytes on the device's stream (recorded like a kernel).
void copy_bytes(Device dev, void* dst, const void* src, std::size_t n);

// Copies height rows of width elements of e bytes between pitched layouts
// (pitches in elements).
void copy_2d(const char* op, Device dev, void* dst, int dst_pitch, const void* src, int src_pitch, int width,
             int height, std::size_t e);

}  // namespace brotensor::gpu
