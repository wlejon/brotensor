#include <brotensor/profile.h>

#include "profile_report.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#if defined(BROTENSOR_HAS_CUDA)
#include "cuda/cuda_profile.h"
#endif
#if defined(BROTENSOR_HAS_VULKAN)
#include "vulkan/vk_profile.h"
#endif
#if defined(BROTENSOR_HAS_METAL)
#include "metal/mtl_profile.h"
#endif

namespace brotensor {

void profile_begin() {
#if defined(BROTENSOR_HAS_CUDA)
    detail::cuda::prof::session_begin();
#endif
#if defined(BROTENSOR_HAS_VULKAN)
    detail::vulkan::prof::session_begin();
#endif
#if defined(BROTENSOR_HAS_METAL)
    detail::metal::prof::session_begin();
#endif
}

std::string profile_end(int iterations) {
    std::string out;
    detail::prof::appendf(out, "brotensor profile (per iteration, %d iteration%s)\n", iterations,
                          iterations == 1 ? "" : "s");
    std::string body;
#if defined(BROTENSOR_HAS_CUDA)
    body += detail::cuda::prof::session_end(iterations);
#endif
#if defined(BROTENSOR_HAS_VULKAN)
    body += detail::vulkan::prof::session_end(iterations);
#endif
#if defined(BROTENSOR_HAS_METAL)
    body += detail::metal::prof::session_end(iterations);
#endif
    out += body.empty() ? std::string("  no GPU work was recorded\n") : body;
    return out;
}

namespace detail {

namespace {

std::string& env_target() {
    static std::string t;
    return t;
}

void report_at_exit() {
    const std::string report = profile_end(1);
    const std::string& target = env_target();
    if (target == "1") {
        std::fputs(report.c_str(), stderr);
        return;
    }
    std::ofstream f(target, std::ios::binary);
    if (f) {
        f << report;
    } else {
        std::fputs(report.c_str(), stderr);
    }
}

}  // namespace

// BROTENSOR_PROFILE=1 profiles the whole process from init() and prints the
// report to stderr at exit; any other value (but 0) is a file to write it to.
void profile_from_env() {
    const char* v = std::getenv("BROTENSOR_PROFILE");
    if (!v || !*v || std::string(v) == "0") return;
    env_target() = v;
    profile_begin();
    std::atexit(report_at_exit);
}

}  // namespace detail

}  // namespace brotensor
