// A tensor held by a static is freed as the process exits, after main has
// returned: what the library keeps of its tensors is still there then.
#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include <cstdio>
#include <memory>

// Made before the library has counted anything, so destroyed after whatever
// the library made for that.
static std::unique_ptr<brotensor::Tensor> g_held;

int main() {
    g_held = std::make_unique<brotensor::Tensor>(brotensor::Tensor::zeros_on(brotensor::Device::CPU, 16, 16));
    if (brotensor::memory_stats(brotensor::Device::CPU).live_count == 0) {
        std::fprintf(stderr, "the held tensor is not counted\n");
        return 1;
    }
    std::puts("held at exit");
    return 0;
}
