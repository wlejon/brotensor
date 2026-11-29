#pragma once

// The CUDA side of brotensor::profile_begin / profile_end (profile.h). GPU
// times come from CUPTI's activity records (loaded at run time, as the driver
// is); the driver wrappers (cuda_driver.cpp) tag each kernel, graph, copy and
// memset they issue with an external correlation id, so a record finds the
// launch that issued it and the work the op reported for it.

#include "cuda_driver.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace brotensor::detail::cuda::prof {

extern std::atomic<bool> g_active;
inline bool active() { return g_active.load(std::memory_order_relaxed); }

// The work of the next kernel this thread launches: floating-point operations
// (on the tensor cores or the FP32 pipes) and the bytes it must move to or
// from DRAM at least. Ignored when no session is active.
void work(double flops, double bytes, bool tensor_cores);

// What the driver wrappers report.
struct Launch {
    CUfunction fn = nullptr;      // kernels (for occupancy)
    std::uint32_t threads = 0;
    std::uint32_t smem = 0;
};
// begin() before issuing, end() after, on the issuing thread; -1 from begin()
// means the launch is not tracked (stream capture in progress).
long long begin();
void end(long long slot, const Launch& l, std::int64_t launch_ns);

// The thread is capturing a graph: launches are not tagged.
void capture_depth(int delta);

void session_begin();
std::string session_end(int iterations);

}  // namespace brotensor::detail::cuda::prof
