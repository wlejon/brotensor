#pragma once

// The device-neutral half of profile_end() (profile.h): each backend that ran
// work in the session hands over what its GPU did, as timed activities, and
// this turns them into the report: the GPU's span, busy time and idle gaps,
// then a table per op (calls, time, idle just before it, fill, achieved
// TFLOP/s and GB/s against the device's peaks where the op reported its work)
// and the heaviest shapes of the ops that name them.

#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::detail::prof {

// One kernel, copy or fill as the GPU timed it.
struct Activity {
    std::string name;
    std::uint64_t start_ns = 0;   // any common origin
    std::uint64_t end_ns = 0;
    bool has_work = false;        // flops / bytes are known
    double flops = 0.0;
    double bytes = 0.0;
    bool tc = false;              // the flops ran on the tensor cores
    std::string shape;            // optional tag the op named
    double fill = -1.0;           // share of the GPU's resident slots its waves filled; < 0 unknown
};

// Device peaks, 0 where unknown (the %pk columns then show "-").
struct Peaks {
    double fp32 = 0.0;   // FLOP/s
    double tc = 0.0;     // FLOP/s
    double bw = 0.0;     // DRAM bytes/s
};

// `head`: the backend's device and peaks lines; `host`: its host-side line(s),
// printed after the GPU line. Times and counts divide by `iterations`.
std::string render(const std::string& head, const std::string& host, std::vector<Activity> acts,
                   const Peaks& peaks, int iterations);

void appendf(std::string& out, const char* fmt, ...);

}  // namespace brotensor::detail::prof
