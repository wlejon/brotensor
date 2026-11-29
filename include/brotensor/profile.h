#pragma once

// Where a GPU region's time goes: every kernel, copy and memset the CUDA
// backend runs between profile_begin() and profile_end(), as the GPU stamped
// it (CUPTI activity records, so nothing is added to the streams), each
// against the device's peak where the op says what work it did.
//
//   brotensor::profile_begin();
//   for (int i = 0; i < iters; ++i) model.run(...);
//   std::fputs(brotensor::profile_end(iters).c_str(), stderr);
//
// The report gives, per iteration:
//   - the GPU span (first start to last end), the time the GPU was busy, and
//     its idle time split into short gaps (launch latency: the host issuing
//     work no faster than the GPU finishes it) and long ones (host work,
//     syncs, copies the host waited on);
//   - the host's submit span and its time inside launch calls, so a region
//     whose GPU span tracks its host span is bound by the host;
//   - per kernel: calls, time, the idle time just before it (a launch-bound
//     kernel collects gaps), waves (blocks / the blocks the GPU holds at
//     once: below 1 the GPU is not filled), and achieved TFLOP/s and GB/s with
//     their share of peak for ops that report their work.
//
// BROTENSOR_PROFILE=1 profiles a whole process with no code change: the
// session starts in init() and the report goes to stderr at exit (any other
// value but 0 names a file to write it to). It then counts model loading and
// first-use kernel compiles too: the per-op table is the part to read.
//
// CUPTI is loaded at run time: BROTENSOR_CUPTI names the library, else the
// newest under $CUDA_PATH/extras/CUPTI/lib64 is used; without it the report
// says so. Tagging each launch costs the host about a microsecond (the report
// prints the measured cost); a launch-bound region slows by that much.
// Other backends: profile_end() returns a line saying profiling is CUDA only.

#include <string>

namespace brotensor {

void profile_begin();

// Ends the region, waits for the GPU, and returns the report; times and
// counts are divided by `iterations`.
std::string profile_end(int iterations = 1);

}  // namespace brotensor
