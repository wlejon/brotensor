// CUDA backend master registration (pure C++ via dynamic Driver API).

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "detail/cuda_check.h"
#include "../gpu/attention.h"
#include "../gpu/conv.h"
#include "../gpu/ops.h"
#include "../gpu/quant.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::detail::cuda {

// ── per-cluster vtable-fill entry points ──
void register_cuda_graph_backend();
void register_cuda_interop_backend();
void register_cuda_side_stream_backend();
void flash_entry(const ::brotensor::gpu::AttnProblem& p);
bool conv_entry(const ::brotensor::gpu::Conv2d& p);
bool quant_entry(const ::brotensor::gpu::QuantLinear& q);
bool quant_grouped_entry(const ::brotensor::gpu::QuantLinear& q);

const ::brotensor::detail::AllocVTable& cuda_alloc_table();
void init_async_pool_for_device(int dev);

// gpu::flash_backward on CUDA: the shared wmma backward for FP16 / BF16 heads
// up to 128 wide, else the shared FMA backward.
inline void flash_bwd_entry(const ::brotensor::gpu::FlashBwd& p) {
    if (!::brotensor::gpu::flash_backward_cm(p)) ::brotensor::gpu::flash_backward_fma(p);
}

}  // namespace brotensor::detail::cuda

extern "C" void brotensor_probe_and_register_cuda() {
    namespace dc = ::brotensor::detail::cuda;
    const int dev_count = dc::device_count();
    if (dev_count <= 0) {
        return;
    }

    ::brotensor::detail::set_cuda_device_count(dev_count);

    for (int i = 0; i < dev_count; ++i) {
        if (dc::set_device(i) != CUDA_SUCCESS) continue;
        dc::init_async_pool_for_device(i);

        CUdevice dev_i = 0;
        if (dc::drv::cuDeviceGet(&dev_i, i) != CUDA_SUCCESS) continue;
        for (int j = 0; j < dev_count; ++j) {
            if (i == j) continue;
            CUdevice dev_j = 0;
            if (dc::drv::cuDeviceGet(&dev_j, j) != CUDA_SUCCESS) continue;
            int can = 0;
            if (dc::drv::cuDeviceCanAccessPeer(&can, dev_i, dev_j) == CUDA_SUCCESS && can) {
                if (CUcontext peer_ctx = dc::primary_context(j)) {
                    (void)dc::drv::cuCtxEnablePeerAccess(peer_ctx, 0);
                }
            }
        }
    }

    (void)dc::set_device(0);

    using ::brotensor::DeviceType;
    using ::brotensor::detail::OpsVTable;

    OpsVTable ops{};
    ::brotensor::gpu::register_launcher(DeviceType::CUDA, &dc::launch_mir, &dc::mir_caps);
    ::brotensor::gpu::register_gemm(DeviceType::CUDA, &dc::gemm_entry);
    ::brotensor::gpu::register_flash(DeviceType::CUDA, &dc::flash_entry, &dc::flash_bwd_entry);
    ::brotensor::gpu::register_conv(DeviceType::CUDA, &dc::conv_entry);
    ::brotensor::gpu::register_quant(DeviceType::CUDA, &dc::quant_entry);
    ::brotensor::gpu::register_quant_grouped(DeviceType::CUDA, &dc::quant_grouped_entry);
    ::brotensor::gpu::fill_vtable(ops);

    ::brotensor::detail::register_backend(DeviceType::CUDA, ops, dc::cuda_alloc_table());
    dc::register_cuda_graph_backend();
    dc::register_cuda_interop_backend();
    dc::register_cuda_side_stream_backend();
}
