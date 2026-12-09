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
    // Bytes the launch reads and writes and the FLOPs it does, for the
    // profiler's roofline report (0 = not reported).
    double bytes = 0.0;
    double flops = 0.0;
};

using LaunchFn = void (*)(const Launch& l, std::span<const Arg> args);

// Called by a backend when it registers its devices.
void register_launcher(DeviceType type, LaunchFn fn);

// Records the kernel on the device. Throws if no backend owns the device.
void launch(const Launch& l, std::span<const Arg> args);
inline void launch(const Launch& l, std::initializer_list<Arg> args) {
    launch(l, std::span<const Arg>(args.begin(), args.size()));
}

// Kernel-visible address of a tensor's data (0 for an empty tensor), for the
// vector-width checks in kernels::vec_lanes.
inline std::uint64_t addr(const void* p) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
}

}  // namespace brotensor::gpu
