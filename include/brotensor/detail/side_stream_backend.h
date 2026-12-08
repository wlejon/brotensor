#pragma once

// Backend side of SideStream (public API: include/brotensor/runtime.h). A
// backend with streams registers begin/end from its probe; SideStream on a
// device whose backend registered none does nothing. Nothing outside
// brotensor's backends includes this header.

#include <brotensor/tensor.h>

namespace brotensor::detail {

struct SideStreamHooks {
    // Route the calling thread's work on device `index` to a new stream;
    // returns what end() needs (null when it changed nothing).
    void* (*begin)(int index) = nullptr;
    // Wait for that stream's work, restore the thread's previous stream,
    // release the stream.
    void (*end)(void* state) = nullptr;
};

void register_side_stream_backend(DeviceType dt, SideStreamHooks hooks);

}  // namespace brotensor::detail
