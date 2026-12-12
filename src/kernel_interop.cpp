#include "brotensor/kernel_interop.h"
#include "brotensor/detail/dispatch.h"
#include "brotensor/runtime.h"
#include "jit/kernel_disk_cache.h"

#include <atomic>
#include <cstring>
#include <stdexcept>

namespace brotensor::interop {

namespace {

std::atomic<detail::VulkanAvailableHook> g_vk_avail{nullptr};
std::atomic<detail::VulkanDispatchHook> g_vk_dispatch{nullptr};
std::atomic<detail::VulkanFloat64Hook> g_vk_f64{nullptr};
std::atomic<detail::UmaHostPtrHook> g_vk_uma{nullptr};
std::atomic<detail::ExternalCanImportHook> g_vk_ext_can{nullptr};
std::atomic<detail::ExternalCopyToTensorHook> g_vk_ext_to_tensor{nullptr};
std::atomic<detail::ExternalCopyFromTensorHook> g_vk_ext_from_tensor{nullptr};
std::atomic<detail::ExternalReleaseHook> g_vk_ext_release{nullptr};
std::atomic<detail::ExternalImportViewHook> g_vk_ext_view{nullptr};

std::atomic<detail::CudaAvailableHook> g_cuda_avail{nullptr};
std::atomic<detail::CudaDispatchHook> g_cuda_dispatch{nullptr};
std::atomic<detail::ExternalCanImportHook> g_cuda_ext_can{nullptr};
std::atomic<detail::ExternalCopyToTensorHook> g_cuda_ext_to_tensor{nullptr};
std::atomic<detail::ExternalCopyFromTensorHook> g_cuda_ext_from_tensor{nullptr};
std::atomic<detail::ExternalReleaseHook> g_cuda_ext_release{nullptr};
std::atomic<detail::ExternalImportViewHook> g_cuda_ext_view{nullptr};

std::atomic<detail::MetalAvailableHook> g_mtl_avail{nullptr};
std::atomic<detail::MetalDispatchHook> g_mtl_dispatch{nullptr};
std::atomic<detail::UmaHostPtrHook> g_mtl_uma{nullptr};
std::atomic<detail::ExternalCanImportHook> g_mtl_ext_can{nullptr};
std::atomic<detail::ExternalReleaseHook> g_mtl_ext_release{nullptr};
std::atomic<detail::ExternalImportViewHook> g_mtl_ext_view{nullptr};

} // namespace

namespace detail {

void register_vulkan_interop_hooks(VulkanAvailableHook avail_fn, VulkanDispatchHook dispatch_fn) {
    g_vk_avail.store(avail_fn, std::memory_order_release);
    g_vk_dispatch.store(dispatch_fn, std::memory_order_release);
}

void register_vulkan_float64_hook(VulkanFloat64Hook f64_fn) {
    g_vk_f64.store(f64_fn, std::memory_order_release);
}

void register_vulkan_external_hooks(UmaHostPtrHook uma_fn, ExternalCanImportHook can_fn,
                                    ExternalCopyToTensorHook to_tensor_fn,
                                    ExternalCopyFromTensorHook from_tensor_fn,
                                    ExternalReleaseHook release_fn) {
    g_vk_uma.store(uma_fn, std::memory_order_release);
    g_vk_ext_can.store(can_fn, std::memory_order_release);
    g_vk_ext_to_tensor.store(to_tensor_fn, std::memory_order_release);
    g_vk_ext_from_tensor.store(from_tensor_fn, std::memory_order_release);
    g_vk_ext_release.store(release_fn, std::memory_order_release);
}

void register_vulkan_external_view_hook(ExternalImportViewHook view_fn) {
    g_vk_ext_view.store(view_fn, std::memory_order_release);
}

void register_cuda_interop_hooks(CudaAvailableHook avail_fn, CudaDispatchHook dispatch_fn) {
    g_cuda_avail.store(avail_fn, std::memory_order_release);
    g_cuda_dispatch.store(dispatch_fn, std::memory_order_release);
}

void register_cuda_external_hooks(ExternalCanImportHook can_fn, ExternalCopyToTensorHook to_tensor_fn,
                                  ExternalCopyFromTensorHook from_tensor_fn, ExternalReleaseHook release_fn) {
    g_cuda_ext_can.store(can_fn, std::memory_order_release);
    g_cuda_ext_to_tensor.store(to_tensor_fn, std::memory_order_release);
    g_cuda_ext_from_tensor.store(from_tensor_fn, std::memory_order_release);
    g_cuda_ext_release.store(release_fn, std::memory_order_release);
}

void register_cuda_external_view_hook(ExternalImportViewHook view_fn) {
    g_cuda_ext_view.store(view_fn, std::memory_order_release);
}

void register_metal_interop_hooks(MetalAvailableHook avail_fn, MetalDispatchHook dispatch_fn) {
    g_mtl_avail.store(avail_fn, std::memory_order_release);
    g_mtl_dispatch.store(dispatch_fn, std::memory_order_release);
}

void register_metal_uma_hook(UmaHostPtrHook uma_fn) {
    g_mtl_uma.store(uma_fn, std::memory_order_release);
}

void register_metal_external_hooks(ExternalCanImportHook can_fn, ExternalReleaseHook release_fn,
                                   ExternalImportViewHook view_fn) {
    g_mtl_ext_can.store(can_fn, std::memory_order_release);
    g_mtl_ext_release.store(release_fn, std::memory_order_release);
    g_mtl_ext_view.store(view_fn, std::memory_order_release);
}

} // namespace detail

bool device_has_float64(Device dev) {
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (resolved.is_cpu()) return true;
    if (resolved.is_cuda()) return brotensor::is_available(resolved);
    if (resolved.is_metal()) return false;
    if (resolved.is_vulkan()) {
        auto fn = g_vk_f64.load(std::memory_order_acquire);
        return fn ? fn(resolved.index) : false;
    }
    return false;
}

TensorBufferView view(const Tensor& t) {
    TensorBufferView out;
    out.bytes = t.bytes();
    out.numel = static_cast<std::size_t>(t.size());
    out.dtype = t.dtype;
    out.device = t.device;
    if (t.device.is_cpu()) {
        out.host_ptr = t.data;
        out.uma_host_ptr = t.data;
    } else if (t.device.is_vulkan() || t.device.is_cuda() || t.device.is_metal()) {
        out.device_address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t.data));
        if (t.data && out.bytes > 0) {
            const Device resolved = brotensor::detail::resolve_device_alias(t.device);
            if (resolved.is_vulkan()) {
                if (auto fn = g_vk_uma.load(std::memory_order_acquire)) {
                    out.uma_host_ptr = fn(resolved.index, t.data, out.bytes);
                }
            } else if (resolved.is_metal()) {
                if (auto fn = g_mtl_uma.load(std::memory_order_acquire)) {
                    out.uma_host_ptr = fn(resolved.index, t.data, out.bytes);
                }
            }
        }
    }
    return out;
}

bool copy_bytes_to_tensor(const void* src_host, std::size_t nbytes, Tensor& dst, std::string* err) {
    if (nbytes == 0) return true;
    if (!src_host) {
        if (err) *err = "copy_bytes_to_tensor: null source host pointer";
        return false;
    }
    if (!dst.data) {
        if (err) *err = "copy_bytes_to_tensor: destination tensor has no allocated storage";
        return false;
    }
    const std::size_t cap = dst.bytes();
    if (nbytes > cap) {
        if (err) *err = "copy_bytes_to_tensor: source byte size exceeds tensor byte size";
        return false;
    }
    if (dst.device.is_cpu()) {
        std::memcpy(dst.data, src_host, nbytes);
        return true;
    }
    try {
        const Device resolved = brotensor::detail::resolve_device_alias(dst.device);
        const auto& alloc = brotensor::detail::alloc_for(resolved);
        if (!alloc.memcpy_h2d) {
            if (err) *err = "copy_bytes_to_tensor: backend does not support memcpy_h2d";
            return false;
        }
        alloc.memcpy_h2d(dst.data, src_host, nbytes, resolved.index);
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool copy_bytes_from_tensor(const Tensor& src, void* dst_host, std::size_t nbytes, std::string* err) {
    if (nbytes == 0) return true;
    if (!dst_host) {
        if (err) *err = "copy_bytes_from_tensor: null destination host pointer";
        return false;
    }
    if (!src.data) {
        if (err) *err = "copy_bytes_from_tensor: source tensor has no allocated storage";
        return false;
    }
    const std::size_t cap = src.bytes();
    if (nbytes > cap) {
        if (err) *err = "copy_bytes_from_tensor: requested byte size exceeds tensor byte size";
        return false;
    }
    if (src.device.is_cpu()) {
        std::memcpy(dst_host, src.data, nbytes);
        return true;
    }
    try {
        const Device resolved = brotensor::detail::resolve_device_alias(src.device);
        const auto& alloc = brotensor::detail::alloc_for(resolved);
        if (!alloc.memcpy_d2h) {
            if (err) *err = "copy_bytes_from_tensor: backend does not support memcpy_d2h";
            return false;
        }
        alloc.memcpy_d2h(dst_host, src.data, nbytes, resolved.index);
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool can_import_external_buffer(Device dev, const std::uint8_t device_uuid[16]) {
    if (!device_uuid) return false;
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (resolved.is_vulkan()) {
        auto fn = g_vk_ext_can.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, device_uuid) : false;
    }
    if (resolved.is_cuda()) {
        auto fn = g_cuda_ext_can.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, device_uuid) : false;
    }
    if (resolved.is_metal()) {
        auto fn = g_mtl_ext_can.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, device_uuid) : false;
    }
    return false;
}

bool copy_external_to_tensor(const ExternalBufferHandle& ext, std::size_t src_offset,
                             Tensor& dst, std::size_t nbytes, std::string* err) {
    if (nbytes == 0) return true;
    if (!dst.data || nbytes > dst.bytes() || src_offset > ext.size_bytes || nbytes > ext.size_bytes - src_offset) {
        if (err) *err = "copy_external_to_tensor: invalid buffer bounds";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(dst.device);
    if (resolved.is_vulkan()) {
        auto fn = g_vk_ext_to_tensor.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, ext, src_offset, dst, nbytes, err) : false;
    }
    if (resolved.is_cuda()) {
        auto fn = g_cuda_ext_to_tensor.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, ext, src_offset, dst, nbytes, err) : false;
    }
    return false;
}

bool copy_tensor_to_external(const Tensor& src, const ExternalBufferHandle& ext,
                             std::size_t dst_offset, std::size_t nbytes, std::string* err) {
    if (nbytes == 0) return true;
    if (!src.data || nbytes > src.bytes() || dst_offset > ext.size_bytes || nbytes > ext.size_bytes - dst_offset) {
        if (err) *err = "copy_tensor_to_external: invalid buffer bounds";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(src.device);
    if (resolved.is_vulkan()) {
        auto fn = g_vk_ext_from_tensor.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, src, ext, dst_offset, nbytes, err) : false;
    }
    if (resolved.is_cuda()) {
        auto fn = g_cuda_ext_from_tensor.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, src, ext, dst_offset, nbytes, err) : false;
    }
    return false;
}

void release_external_buffer(std::uint64_t id) {
    if (id == 0) return;
    if (auto fn = g_vk_ext_release.load(std::memory_order_acquire)) fn(id);
    if (auto fn = g_cuda_ext_release.load(std::memory_order_acquire)) fn(id);
    if (auto fn = g_mtl_ext_release.load(std::memory_order_acquire)) fn(id);
}

bool import_external_tensor_view(Device dev, const ExternalBufferHandle& ext,
                                 std::size_t byte_offset, int rows, int cols, Dtype dt,
                                 Tensor& out_view, std::string* err) {
    if (rows < 0 || cols < 0) {
        if (err) *err = "import_external_tensor_view: negative dimensions";
        return false;
    }
    const std::size_t need_bytes = dtype_storage_bytes(dt, static_cast<std::int64_t>(rows) * cols);
    if (byte_offset > ext.size_bytes || need_bytes > ext.size_bytes - byte_offset) {
        if (err) *err = "import_external_tensor_view: view range exceeds external buffer size";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (resolved.is_vulkan()) {
        auto fn = g_vk_ext_view.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, ext, byte_offset, rows, cols, dt, out_view, err) : false;
    }
    if (resolved.is_cuda()) {
        auto fn = g_cuda_ext_view.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, ext, byte_offset, rows, cols, dt, out_view, err) : false;
    }
    if (resolved.is_metal()) {
        auto fn = g_mtl_ext_view.load(std::memory_order_acquire);
        return fn ? fn(resolved.index, ext, byte_offset, rows, cols, dt, out_view, err) : false;
    }
    if (err) *err = "import_external_tensor_view: unsupported device backend";
    return false;
}

bool vulkan_spirv_dispatch_available(Device dev) {
    auto fn = g_vk_avail.load(std::memory_order_acquire);
    if (!fn) return false;
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_vulkan()) return false;
    return fn(resolved.index);
}

bool dispatch_spirv(Device dev, const SpirvDispatchDesc& desc, std::string* err) {
    auto fn = g_vk_dispatch.load(std::memory_order_acquire);
    if (!fn) {
        if (err) *err = "brotensor: Vulkan SPIR-V interop backend is not available";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_vulkan()) {
        if (err) *err = "brotensor: dispatch_spirv requires a Vulkan-capable device";
        return false;
    }
    return fn(resolved.index, desc, err);
}

bool cuda_ptx_dispatch_available(Device dev) {
    auto fn = g_cuda_avail.load(std::memory_order_acquire);
    if (!fn) return false;
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_cuda()) return false;
    return fn(resolved.index);
}

bool dispatch_ptx(Device dev, const PtxDispatchDesc& desc, std::string* err) {
    auto fn = g_cuda_dispatch.load(std::memory_order_acquire);
    if (!fn) {
        if (err) *err = "brotensor: CUDA PTX interop backend is not available";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_cuda()) {
        if (err) *err = "brotensor: dispatch_ptx requires a CUDA device";
        return false;
    }
    return fn(resolved.index, desc, err);
}

bool metal_msl_dispatch_available(Device dev) {
    auto fn = g_mtl_avail.load(std::memory_order_acquire);
    if (!fn) return false;
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_metal()) return false;
    return fn(resolved.index);
}

bool dispatch_msl(Device dev, const MslDispatchDesc& desc, std::string* err) {
    auto fn = g_mtl_dispatch.load(std::memory_order_acquire);
    if (!fn) {
        if (err) *err = "brotensor: Metal MSL interop backend is not available";
        return false;
    }
    const Device resolved = brotensor::detail::resolve_device_alias(dev);
    if (!resolved.is_metal()) {
        if (err) *err = "brotensor: dispatch_msl requires a Metal device";
        return false;
    }
    return fn(resolved.index, desc, err);
}

bool store_cached_blob(const char* kind, const char* signature, const void* data, std::size_t bytes) {
    if (!kind || !signature) return false;
    return jit::KernelDiskCache::instance().store_blob(kind, signature, data, bytes);
}

bool load_cached_blob(const char* kind, const char* signature, std::vector<std::uint8_t>& out) {
    if (!kind || !signature) return false;
    return jit::KernelDiskCache::instance().load_blob(kind, signature, out);
}

} // namespace brotensor::interop
