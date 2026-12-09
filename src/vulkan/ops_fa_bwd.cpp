// Vulkan's gpu::flash_backward entry: the shared cooperative-matrix backward
// (src/gpu/flash_bwd_kernels.cpp) on a device with 16-bit cooperative matrix,
// else the shared FMA backward, plus the test hooks of detail/attention.h.

#include "detail/attention.h"
#include "detail/device.h"

#include "../gpu/attention.h"

#include <atomic>

namespace brotensor::detail::vulkan {

namespace {

std::atomic<int> g_override{0};
thread_local const char* t_last_path = "";

}  // namespace

void flash_bwd_entry(const gpu::FlashBwd& p) {
    t_last_path = "";
    if (p.lq == 0 || p.lk == 0 || p.heads == 0 || p.hd == 0) return;
    const int mode = g_override.load(std::memory_order_relaxed);
    if (mode != 1 && device(p.dev.index).info().coopmat_f16 && gpu::flash_backward_cm(p, mode != 3)) {
        t_last_path = "coopmat";
        return;
    }
    t_last_path = "fma";
    gpu::flash_backward_fma(p);
}

void set_fa_backward_override(int mode) { g_override.store(mode, std::memory_order_relaxed); }
const char* fa_backward_last_path() { return t_last_path; }

}  // namespace brotensor::detail::vulkan
