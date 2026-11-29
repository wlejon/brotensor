#include <brotensor/profile.h>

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

}  // namespace brotensor
