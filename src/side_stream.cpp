// Device-neutral SideStream (public API: include/brotensor/runtime.h). The
// stream mechanics live in the backends (detail/side_stream_backend.h).

#include <brotensor/detail/dispatch.h>
#include <brotensor/detail/side_stream_backend.h>
#include <brotensor/runtime.h>

#include <array>
#include <stdexcept>

namespace brotensor {

namespace detail {

namespace {

// Written by the backends' probes (single-threaded, inside init()).
std::array<SideStreamHooks, 5> g_hooks{};

}  // namespace

void register_side_stream_backend(DeviceType dt, SideStreamHooks hooks) {
    const int i = static_cast<int>(dt);
    if (i < 0 || i >= static_cast<int>(g_hooks.size())) {
        throw std::runtime_error("brotensor: register_side_stream_backend: bad device type");
    }
    g_hooks[static_cast<std::size_t>(i)] = hooks;
}

}  // namespace detail

SideStream::SideStream(Device d) {
    d = detail::resolve_device_alias(d);
    const int i = static_cast<int>(d.type);
    if (i < 0 || i >= static_cast<int>(detail::g_hooks.size())) return;
    const detail::SideStreamHooks& h = detail::g_hooks[static_cast<std::size_t>(i)];
    if (!h.begin || !detail::is_registered(d)) return;
    type_ = d.type;
    state_ = h.begin(d.index);
}

SideStream::~SideStream() {
    if (!state_) return;
    const detail::SideStreamHooks& h = detail::g_hooks[static_cast<std::size_t>(static_cast<int>(type_))];
    if (h.end) h.end(state_);
}

}  // namespace brotensor
