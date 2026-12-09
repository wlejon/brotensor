#include "launch.h"
#include "attention.h"
#include "common.h"
#include "conv.h"
#include "quant.h"

#include <brotensor/detail/dispatch.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::gpu {

namespace {

struct Backend {
    LaunchFn launch = nullptr;
    CapsFn caps = nullptr;
    GemmFn gemm = nullptr;
    FlashFn flash = nullptr;
    FlashBwdFn flash_bwd = nullptr;
    ConvFn conv = nullptr;
    QuantFn quant = nullptr;
    QuantFn quant_grouped = nullptr;
};

// Indexed by DeviceType. Written once per backend at registration, before any
// op runs; read without a lock on every launch.
std::array<Backend, 5>& backends() {
    static std::array<Backend, 5> b{};
    return b;
}

const Backend& backend(Device dev) {
    const auto t = static_cast<std::size_t>(dev.type);
    if (t >= backends().size() || !backends()[t].launch) {
        throw std::runtime_error(std::string("brotensor: no GPU launcher for device ") + device_name(dev));
    }
    return backends()[t];
}

}  // namespace

void register_launcher(DeviceType type, LaunchFn fn, CapsFn caps) {
    Backend& b = backends()[static_cast<std::size_t>(type)];
    b.launch = fn;
    b.caps = caps;
}

void register_gemm(DeviceType type, GemmFn fn) {
    backends()[static_cast<std::size_t>(type)].gemm = fn;
}

void launch(const Launch& l, std::span<const Arg> args) {
    backend(l.dev).launch(l, args);
}

void gemm(const Gemm& g) {
    const Backend& b = backend(g.dev);
    if (!b.gemm) fail(g.op, std::string("no GEMM registered for ") + device_name(g.dev));
    b.gemm(g);
}

void register_flash(DeviceType type, FlashFn fwd, FlashBwdFn bwd) {
    Backend& b = backends()[static_cast<std::size_t>(type)];
    b.flash = fwd;
    b.flash_bwd = bwd;
}

void flash(const AttnProblem& p) {
    const Backend& b = backend(p.dev);
    if (!b.flash) fail(p.op, std::string("no flash attention registered for ") + device_name(p.dev));
    b.flash(p);
}

void flash_backward(const FlashBwd& p) {
    const Backend& b = backend(p.dev);
    if (!b.flash_bwd) fail(p.op, std::string("no flash attention backward registered for ") + device_name(p.dev));
    b.flash_bwd(p);
}

void register_conv(DeviceType type, ConvFn fn) {
    backends()[static_cast<std::size_t>(type)].conv = fn;
}

ConvFn conv_entry(Device dev) {
    return backend(dev).conv;
}

void register_quant(DeviceType type, QuantFn fn) {
    backends()[static_cast<std::size_t>(type)].quant = fn;
}

QuantFn quant_entry(Device dev) {
    return backend(dev).quant;
}

void register_quant_grouped(DeviceType type, QuantFn fn) {
    backends()[static_cast<std::size_t>(type)].quant_grouped = fn;
}

QuantFn quant_grouped_entry(Device dev) {
    return backend(dev).quant_grouped;
}

Caps caps(Device dev) {
    const Backend& b = backend(dev);
    return b.caps ? b.caps(dev) : Caps{};
}

std::uint32_t subgroup_lanes(Device dev, std::uint32_t want, std::uint32_t& pin) {
    const Caps c = caps(dev);
    pin = 0;
    if (c.min_subgroup <= want && want <= c.max_subgroup && c.min_subgroup != c.max_subgroup) {
        pin = want;
        return want;
    }
    if (c.subgroup == want) return want;
    return std::min(want, std::max<std::uint32_t>(1, c.subgroup));
}

void launch_args(const Launch& l, std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
                 std::initializer_list<float> flts) {
    std::vector<Arg> args;
    args.reserve(ptrs.size() + ints.size() + flts.size());
    for (const void* p : ptrs) args.emplace_back(p);
    for (std::int32_t i : ints) args.emplace_back(i);
    for (float f : flts) args.emplace_back(f);
    launch(l, args);
}

void copy_bytes(Device dev, void* dst, const void* src, std::size_t n) {
    if (n == 0 || dst == src) return;
    detail::alloc_for(dev).memcpy_d2d(dst, src, n, dev.index);
}

}  // namespace brotensor::gpu
