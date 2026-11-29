#include <brotensor/profile.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(BROTENSOR_HAS_CUDA)
#include "cuda/cuda_profile.h"
#endif

namespace brotensor {

void profile_begin() {
#if defined(BROTENSOR_HAS_CUDA)
    detail::cuda::prof::session_begin();
#endif
}

std::string profile_end(int iterations) {
#if defined(BROTENSOR_HAS_CUDA)
    return detail::cuda::prof::session_end(iterations);
#else
    (void)iterations;
    return "brotensor profile: CUDA only; this build has no CUDA backend\n";
#endif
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
    if (std::FILE* f = std::fopen(target.c_str(), "wb")) {
        std::fputs(report.c_str(), f);
        std::fclose(f);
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
