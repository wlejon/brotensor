#pragma once

// The Metal side of brotensor::profile_begin / profile_end (profile.h). Every
// op encodes its own compute or blit pass, made by compute_encoder() /
// blit_encoder(); while a session runs, those passes carry a timestamp
// counter sample buffer and the GPU stamps each one's start and end (stage
// boundary sampling, which Apple GPUs support). GPU ticks map to nanoseconds
// by sampling the GPU and host clocks together at both ends of the session.

#include <string>

namespace brotensor::detail::metal::prof {

void session_begin();
// The device's report section; empty when no pass was timed.
std::string session_end(int iterations);

}  // namespace brotensor::detail::metal::prof

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace brotensor::metal_impl {

// The pass an op encodes into `cmd`, timed under `name` during a session.
id<MTLComputeCommandEncoder> compute_encoder(id<MTLCommandBuffer> cmd, const char* name);
// `bytes`: the traffic the blit moves (a copy reads and writes, a fill writes).
id<MTLBlitCommandEncoder> blit_encoder(id<MTLCommandBuffer> cmd, const char* name, double bytes);

}  // namespace brotensor::metal_impl
#endif
