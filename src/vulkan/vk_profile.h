#pragma once

// The Vulkan side of brotensor::profile_begin / profile_end (profile.h): each
// device's Stream brackets the commands it records with timestamp queries
// while a session runs (detail/stream.h), named after their pipelines'
// shaders. A device created during a session joins it.

#include <string>

namespace brotensor::detail::vulkan {

class DeviceCtx;

namespace prof {

void session_begin();
// The report section of every device that ran work; empty when none did.
std::string session_end(int iterations);
void device_created(DeviceCtx& d);

}  // namespace prof

}  // namespace brotensor::detail::vulkan
