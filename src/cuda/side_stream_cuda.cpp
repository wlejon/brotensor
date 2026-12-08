// SideStream on CUDA: a non-blocking stream at the lowest priority, made the
// calling thread's current stream (public API: include/brotensor/runtime.h).
// Non-blocking means the legacy default stream other threads issue on does
// not synchronise with it, in either direction.

#include "cuda_driver.h"
#include "detail/cuda_check.h"

#include <brotensor/detail/side_stream_backend.h>

namespace brotensor {
void* cuda_current_stream(int dev);
}

namespace brotensor::detail::cuda {

void cuda_set_stream(void* stream, int dev);

namespace {

struct State {
    CUstream stream = nullptr;
    void* prev = nullptr;
    int dev = 0;
};

void* begin(int index) {
    BROTENSOR_CUDA_CHECK(set_device(index));
    ensure_context(index);
    int least = 0, greatest = 0;
    CUstream s = nullptr;
    if (drv::cuCtxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS &&
        drv::cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, least) == CUDA_SUCCESS) {
        // the lowest priority the device has
    } else {
        BROTENSOR_CUDA_CHECK(drv::cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    }
    auto* st = new State;
    st->stream = s;
    st->dev = index;
    st->prev = ::brotensor::cuda_current_stream(index);
    cuda_set_stream(s, index);
    return st;
}

void end(void* p) {
    auto* st = static_cast<State*>(p);
    (void)set_device(st->dev);
    (void)drv::cuStreamSynchronize(st->stream);
    cuda_set_stream(st->prev, st->dev);
    (void)drv::cuStreamDestroy(st->stream);
    delete st;
}

}  // namespace

void register_cuda_side_stream_backend() {
    ::brotensor::detail::register_side_stream_backend(DeviceType::CUDA, SideStreamHooks{&begin, &end});
}

}  // namespace brotensor::detail::cuda
