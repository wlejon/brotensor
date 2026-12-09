#include "launch.h"
#include "common.h"

#include <brotensor/detail/dispatch.h>

#include <array>
#include <stdexcept>
#include <string>

namespace brotensor::gpu {

namespace {

// Indexed by DeviceType. Written once per backend at registration, before any
// op runs; read without a lock on every launch.
std::array<LaunchFn, 5>& launchers() {
    static std::array<LaunchFn, 5> fns{};
    return fns;
}

}  // namespace

void register_launcher(DeviceType type, LaunchFn fn) {
    launchers()[static_cast<std::size_t>(type)] = fn;
}

void launch(const Launch& l, std::span<const Arg> args) {
    const auto t = static_cast<std::size_t>(l.dev.type);
    LaunchFn fn = t < launchers().size() ? launchers()[t] : nullptr;
    if (!fn) {
        throw std::runtime_error(std::string("brotensor: no GPU launcher for device ") + device_name(l.dev));
    }
    fn(l, args);
}

void copy_bytes(Device dev, void* dst, const void* src, std::size_t n) {
    if (n == 0 || dst == src) return;
    detail::alloc_for(dev).memcpy_d2d(dst, src, n, dev.index);
}

}  // namespace brotensor::gpu
