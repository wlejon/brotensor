#pragma once
// Zero-copy interop between brotensor::Tensor and external compute kernels
// (e.g. brokernel CPU/SPIR-V kernels):
//   - tensor buffer views (host pointer or Vulkan BDA device address)
//   - byte-level H2D / D2H transfers preserving existing Tensor storage
//   - push-constant SPIR-V compute dispatch on brotensor's Vulkan stream

#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::interop {

struct TensorBufferView {
    void* host_ptr = nullptr;
    /// Non-null on Unified Memory architectures (Apple Metal shared buffers or
    /// host-coherent Vulkan UMA tensors) after syncing the owning device stream.
    void* uma_host_ptr = nullptr;
    std::uint64_t device_address = 0;
    std::size_t bytes = 0;
    std::size_t numel = 0;
    Dtype dtype = Dtype::FP32;
    Device device = Device::CPU;

    bool is_gpu() const noexcept { return device.is_gpu(); }
    bool is_vulkan() const noexcept { return device.is_vulkan(); }
    bool is_cuda() const noexcept { return device.is_cuda(); }
    bool is_metal() const noexcept { return device.is_metal(); }
};

/// Returns true when `dev` supports IEEE 754 float64 arithmetic in compute kernels
/// (CPU: true, CUDA: true, Metal: false, Vulkan: physical device `shaderFloat64`).
bool device_has_float64(Device dev);

/// Returns a zero-copy buffer view of `t` on its owning device.
/// For CPU tensors, `host_ptr` is `t.data`; for Vulkan tensors, `device_address`
/// is the buffer device address (`VkDeviceAddress`) carried in `t.data`.
TensorBufferView view(const Tensor& t);

/// Copies `nbytes` from host memory `src_host` into `dst` in-place (preserving
/// `dst.data` allocation/device address). Requires `dst.data != nullptr` and `nbytes <= dst.bytes()`.
bool copy_bytes_to_tensor(const void* src_host, std::size_t nbytes, Tensor& dst, std::string* err = nullptr);

/// Copies `nbytes` from `src` (CPU or GPU, synced) into host memory `dst_host`.
bool copy_bytes_from_tensor(const Tensor& src, void* dst_host, std::size_t nbytes, std::string* err = nullptr);

/// Exported external GPU memory buffer handle (Vulkan OPAQUE_FD / OPAQUE_WIN32)
/// used for device-to-device transfers between an external Vulkan engine and
/// brotensor's Vulkan or CUDA backend without CPU staging.
struct ExternalBufferHandle {
    std::uint64_t id = 0;
    std::uint8_t device_uuid[16]{};
    std::size_t size_bytes = 0;
    int fd = -1;
    void* win32_handle = nullptr;
    /// A page-aligned host allocation of `size_bytes` (a multiple of the page
    /// size) the exporter owns, e.g. one it imported with
    /// VK_EXT_external_memory_host. Metal (unified memory) wraps it in place.
    void* host_ptr = nullptr;
};

/// Returns true when `dev` matches `device_uuid` (Vulkan or CUDA) and supports
/// external memory import for device-to-device copies. Metal imports a
/// `host_ptr` handle and ignores the UUID.
bool can_import_external_buffer(Device dev, const std::uint8_t device_uuid[16]);

/// Device-to-device copy from an exported external buffer into `dst` (syncs
/// the backend stream before returning). Returns false if import is unsupported
/// or fails so the caller can fall back cleanly.
bool copy_external_to_tensor(const ExternalBufferHandle& ext, std::size_t src_offset,
                             Tensor& dst, std::size_t nbytes, std::string* err = nullptr);

/// Device-to-device copy from `src` into an exported external buffer (syncs
/// the backend stream before returning). Returns false if import is unsupported
/// or fails so the caller can fall back cleanly.
bool copy_tensor_to_external(const Tensor& src, const ExternalBufferHandle& ext,
                             std::size_t dst_offset, std::size_t nbytes, std::string* err = nullptr);

/// Releases any cached imported Vulkan/CUDA handles associated with `id`.
void release_external_buffer(std::uint64_t id);

/// Imports an exported external GPU memory buffer (`OPAQUE_FD` / `OPAQUE_WIN32`) directly
/// into `dev` (Vulkan or CUDA), or a `host_ptr` handle into Metal, and wraps `[byte_offset, byte_offset + storage_bytes)`
/// as a zero-copy `Tensor::view` sharing the exact physical VRAM.
bool import_external_tensor_view(Device dev, const ExternalBufferHandle& ext,
                                 std::size_t byte_offset, int rows, int cols, Dtype dt,
                                 Tensor& out_view, std::string* err = nullptr);

struct SpirvDispatchDesc {
    const std::uint32_t* words = nullptr;
    std::size_t word_count = 0;
    const char* entry_name = "main";
    std::uint32_t local_size[3] = {64, 1, 1};
    std::uint32_t groups[3] = {1, 1, 1};
    const void* push_data = nullptr;
    std::uint32_t push_bytes = 0;
    bool local_size_spec_constants = true;
};

/// Returns true when `dev` is a Vulkan device ready for `dispatch_spirv`.
bool vulkan_spirv_dispatch_available(Device dev = Device::vulkan(0));

/// Dispatches an arbitrary BDA push-constant SPIR-V kernel directly on `dev`'s
/// brotensor Vulkan stream (ordered with preceding/subsequent brotensor ops).
bool dispatch_spirv(Device dev, const SpirvDispatchDesc& desc, std::string* err = nullptr);

struct PtxDispatchDesc {
    const char* ptx = nullptr;
    std::size_t ptx_bytes = 0;
    const char* entry_name = nullptr;
    std::uint32_t local_size[3] = {64, 1, 1};
    std::uint32_t groups[3] = {1, 1, 1};
    void** kernel_params = nullptr;
    std::uint32_t shared_bytes = 0;
};

/// Returns true when `dev` is a CUDA device ready for zero-copy `dispatch_ptx`.
bool cuda_ptx_dispatch_available(Device dev = Device::cuda(0));

/// JIT-compiles (cached) and launches a PTX kernel directly on `dev`'s
/// brotensor CUDA stream (ordered with preceding/subsequent brotensor ops).
bool dispatch_ptx(Device dev, const PtxDispatchDesc& desc, std::string* err = nullptr);

struct MslDispatchDesc {
    const char* msl = nullptr;
    std::size_t msl_bytes = 0;
    const char* entry_name = nullptr;
    std::uint32_t local_size[3] = {64, 1, 1};
    std::uint32_t groups[3] = {1, 1, 1};
    const void* const* buffer_ptrs = nullptr;
    std::uint32_t buffer_count = 0;
    const void* scalar_data = nullptr;
    std::uint32_t scalar_bytes = 0;
    /// Buffer binding index for `scalar_data`. When 0, defaults to `buffer_count`.
    std::uint32_t scalar_buffer_index = 0;
};

/// Returns true when `dev` is a Metal device ready for zero-copy `dispatch_msl`.
bool metal_msl_dispatch_available(Device dev = Device::Metal);

/// Compiles (cached) and dispatches an MSL compute kernel directly on `dev`'s
/// brotensor Metal command queue (ordered with preceding/subsequent brotensor ops).
bool dispatch_msl(Device dev, const MslDispatchDesc& desc, std::string* err = nullptr);

/// Stores a raw binary artifact under `(kind, signature)` in brotensor's
/// persistent on-disk kernel cache (returns false when the cache is disabled).
bool store_cached_blob(const char* kind, const char* signature, const void* data, std::size_t bytes);

/// Loads a raw binary artifact under `(kind, signature)` from brotensor's
/// persistent on-disk kernel cache (returns false on miss or when disabled).
bool load_cached_blob(const char* kind, const char* signature, std::vector<std::uint8_t>& out);

namespace detail {
using VulkanDispatchHook = bool (*)(int device_index, const SpirvDispatchDesc& desc, std::string* err);
using VulkanAvailableHook = bool (*)(int device_index);
using VulkanFloat64Hook = bool (*)(int device_index);
using UmaHostPtrHook = void* (*)(int device_index, const void* data, std::size_t nbytes);
using ExternalCanImportHook = bool (*)(int device_index, const std::uint8_t device_uuid[16]);
using ExternalCopyToTensorHook = bool (*)(int device_index, const ExternalBufferHandle& ext, std::size_t src_offset,
                                          Tensor& dst, std::size_t nbytes, std::string* err);
using ExternalCopyFromTensorHook = bool (*)(int device_index, const Tensor& src, const ExternalBufferHandle& ext,
                                            std::size_t dst_offset, std::size_t nbytes, std::string* err);
using ExternalReleaseHook = void (*)(std::uint64_t id);
using ExternalImportViewHook = bool (*)(int device_index, const ExternalBufferHandle& ext,
                                        std::size_t byte_offset, int rows, int cols, Dtype dt,
                                        Tensor& out_view, std::string* err);

void register_vulkan_interop_hooks(VulkanAvailableHook avail_fn, VulkanDispatchHook dispatch_fn);
void register_vulkan_float64_hook(VulkanFloat64Hook f64_fn);
void register_vulkan_external_hooks(UmaHostPtrHook uma_fn, ExternalCanImportHook can_fn,
                                    ExternalCopyToTensorHook to_tensor_fn,
                                    ExternalCopyFromTensorHook from_tensor_fn,
                                    ExternalReleaseHook release_fn);
void register_vulkan_external_view_hook(ExternalImportViewHook view_fn);

using CudaDispatchHook = bool (*)(int device_index, const PtxDispatchDesc& desc, std::string* err);
using CudaAvailableHook = bool (*)(int device_index);
void register_cuda_interop_hooks(CudaAvailableHook avail_fn, CudaDispatchHook dispatch_fn);
void register_cuda_external_hooks(ExternalCanImportHook can_fn, ExternalCopyToTensorHook to_tensor_fn,
                                  ExternalCopyFromTensorHook from_tensor_fn, ExternalReleaseHook release_fn);
void register_cuda_external_view_hook(ExternalImportViewHook view_fn);

using MetalDispatchHook = bool (*)(int device_index, const MslDispatchDesc& desc, std::string* err);
using MetalAvailableHook = bool (*)(int device_index);
void register_metal_interop_hooks(MetalAvailableHook avail_fn, MetalDispatchHook dispatch_fn);
void register_metal_uma_hook(UmaHostPtrHook uma_fn);
void register_metal_external_hooks(ExternalCanImportHook can_fn, ExternalReleaseHook release_fn,
                                   ExternalImportViewHook view_fn);
} // namespace detail

} // namespace brotensor::interop
