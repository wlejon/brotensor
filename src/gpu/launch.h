#pragma once

// One MIR kernel launch on whichever GPU backend owns a device. The ops in
// src/gpu/ are written once over this interface; each GPU backend (CUDA,
// Vulkan, Metal) registers a LaunchFn that compiles the key for its target
// (PTX, SPIR-V, MSL), caches it, marshals the arguments and records the
// dispatch on the device's current stream.
//
// Arguments are passed in the order the MIR function declares its parameters.
// Every Tensor::data is a pointer the kernel can address on all three
// backends (a CUDA device pointer, a Vulkan buffer device address, a Metal
// GPU address), so a Ptr argument is just the tensor's data.

#include "../kernels/mir_key.h"

#include <brotensor/tensor.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>

namespace brotensor::gpu {

struct Arg {
    enum class Kind : std::uint8_t { Ptr, I32, U64, F32 };
    Kind kind;
    union {
        const void* p;
        std::int32_t i;
        std::uint64_t u;
        float f;
    };

    Arg(const void* v) : kind(Kind::Ptr), p(v) {}
    Arg(std::nullptr_t) : kind(Kind::Ptr), p(nullptr) {}
    Arg(std::int32_t v) : kind(Kind::I32), i(v) {}
    Arg(std::uint32_t v) : kind(Kind::I32), i(static_cast<std::int32_t>(v)) {}
    Arg(std::uint64_t v) : kind(Kind::U64), u(v) {}
    Arg(float v) : kind(Kind::F32), f(v) {}
};

struct Grid {
    std::uint32_t x = 1, y = 1, z = 1;
};

struct Launch {
    // The op, for errors and the profiler.
    const char* op = "mir";
    Device dev = Device::CPU;
    kernels::MirKey key;
    Grid grid;
    // Dynamic shared memory in bytes (CUDA only; SPIR-V and MSL size shared
    // memory statically).
    std::uint32_t smem = 0;
    // A subgroup width the kernel requires (0 = the device's default). Only
    // a width inside the device's pinnable range (Caps) may be asked for.
    std::uint32_t subgroup = 0;
    // Bytes the launch reads and writes and the FLOPs it does, for the
    // profiler's roofline report (0 = not reported).
    double bytes = 0.0;
    double flops = 0.0;
};

using LaunchFn = void (*)(const Launch& l, std::span<const Arg> args);

// What a kernel planner needs to know about a device. CUDA warps and Apple
// simdgroups are 32 lanes and fixed; a Vulkan device reports its default
// width and, with subgroup size control, the range a pipeline may pin.
struct Caps {
    std::uint32_t subgroup = 32;
    std::uint32_t min_subgroup = 32;
    std::uint32_t max_subgroup = 32;
    // Workgroups guaranteed to be resident at once (one per CUDA SM), for
    // persistent kernels that barrier across the grid; 0 = no such guarantee.
    std::uint32_t resident_groups = 0;
    // Static shared (threadgroup) memory a workgroup may use, in bytes.
    std::uint32_t shared_bytes = 32768;
};

using CapsFn = Caps (*)(Device dev);

// Called by a backend when it registers its devices. caps may be null for a
// backend whose devices all have the default Caps.
void register_launcher(DeviceType type, LaunchFn fn, CapsFn caps = nullptr);

Caps caps(Device dev);

// Lanes for a kernel that wants `want`-wide subgroups: want itself when the
// device runs or can pin it (pin is then set to want if pinning is needed),
// else the device's narrower default width.
std::uint32_t subgroup_lanes(Device dev, std::uint32_t want, std::uint32_t& pin);

// Records the kernel on the device. Throws if no backend owns the device.
void launch(const Launch& l, std::span<const Arg> args);
inline void launch(const Launch& l, std::initializer_list<Arg> args) {
    launch(l, std::span<const Arg>(args.begin(), args.size()));
}

// One GEMM, C[z](m, n) = op(A[z]) op(B[z]) (+ bias) then the epilogue, z <
// batch. Each backend owns its GEMM (kernel choice by shape, dtype and
// device: tensor-core / cooperative-matrix / simdgroup tiles, the GEMV for a
// few rows, the SIMT fallback) and registers it with register_gemm; the ops
// in src/gpu/ build on it.
struct Gemm {
    const char* op = "gemm";  // for errors and the profiler
    Device dev = Device::CPU;
    const void* a = nullptr;  // (m, k) with row pitch lda, or (k, m) when ta
    const void* b = nullptr;  // (n, k) with row pitch ldb, or (k, n) when nb
    void* c = nullptr;        // (m, n) with row pitch ldc (n / 2 columns for the GLUs)
    const void* bias = nullptr;      // n elements in dc, or null
    const void* residual = nullptr;  // C's shape, added by EPI_RESIDUAL_ADD
    Dtype da = Dtype::FP32, db = Dtype::FP32, dc = Dtype::FP32;
    int m = 0, n = 0, k = 0;
    int lda = 0, ldb = 0, ldc = 0;
    bool ta = false;
    bool nb = false;
    int batch = 1;
    long long sa = 0, sb = 0, sc = 0;  // batch strides in elements; 0 broadcasts
    int epi = 0;                       // EPI_* (op_codes.h)
    int act = 0;                       // LACT_*
    // An FP32 A that is an op's own intermediate may be rounded to 16 bits to
    // reach a faster kernel (Vulkan cooperative matrix); public FP32-activation
    // ops leave it false.
    bool round_a = false;
    // Scratch the backend may grow and keep for split-K partials (CUDA), and
    // permission to accumulate partly in 16 bits for speed (CUDA hybrid MMA).
    Tensor* workspace = nullptr;
    bool fast_accum = false;
};

using GemmFn = void (*)(const Gemm& g);

void register_gemm(DeviceType type, GemmFn fn);

// Records the GEMM on g.dev. Throws if no backend owns the device or the
// backend has no kernel for the dtype / layout mix.
void gemm(const Gemm& g);

// Kernel-visible address of a tensor's data (0 for an empty tensor), for the
// vector-width checks in kernels::vec_lanes.
inline std::uint64_t addr(const void* p) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
}

}  // namespace brotensor::gpu
