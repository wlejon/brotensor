#include "brotensor/kernel_interop.h"
#include "brotensor/runtime.h"
#include "cuda_driver.h"
#include "cuda_jit_engine.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace brotensor::detail::cuda {

namespace {

std::uint64_t fnv1a_bytes(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

bool cuda_interop_available(int device_index) {
    if (device_index < 0 || !jit::CudaJitEngine::instance().is_available()) {
        return false;
    }
    return device_index < device_count();
}

bool cuda_interop_dispatch_ptx(int device_index, const interop::PtxDispatchDesc& desc, std::string* err) {
    if (!desc.ptx || desc.ptx_bytes == 0) {
        if (err) *err = "dispatch_ptx: empty PTX module";
        return false;
    }
    if (!desc.entry_name || !desc.entry_name[0]) {
        if (err) *err = "dispatch_ptx: missing kernel entry name";
        return false;
    }

    const CUresult devErr = set_device(device_index);
    if (devErr != CUDA_SUCCESS) {
        const char* es = nullptr;
        (void)drv::cuGetErrorString(devErr, &es);
        if (err) *err = std::string("dispatch_ptx: set_device failed: ") + (es ? es : std::to_string(devErr));
        return false;
    }

    try {
        const std::size_t ptxLen =
            (desc.ptx[desc.ptx_bytes - 1] == '\0') ? (desc.ptx_bytes - 1) : desc.ptx_bytes;
        const std::uint64_t hash = fnv1a_bytes(desc.ptx, ptxLen);
        char keyBuf[96];
        std::snprintf(keyBuf, sizeof(keyBuf), "ptx_interop_%016llx_%zu_%s",
                      static_cast<unsigned long long>(hash), ptxLen, desc.entry_name);

        std::string ptxStr(desc.ptx, ptxLen);
        CUfunction fn = jit::CudaJitEngine::instance().get_function(keyBuf, ptxStr, desc.entry_name);

        CUstream stream = jit::resolve_stream(nullptr);
        const unsigned int gx = desc.groups[0] ? desc.groups[0] : 1u;
        const unsigned int gy = desc.groups[1] ? desc.groups[1] : 1u;
        const unsigned int gz = desc.groups[2] ? desc.groups[2] : 1u;
        const unsigned int bx = desc.local_size[0] ? desc.local_size[0] : 1u;
        const unsigned int by = desc.local_size[1] ? desc.local_size[1] : 1u;
        const unsigned int bz = desc.local_size[2] ? desc.local_size[2] : 1u;

        const CUresult res = drv::cuLaunchKernel(
            fn, gx, gy, gz, bx, by, bz, desc.shared_bytes, stream, desc.kernel_params, nullptr);
        if (res != CUDA_SUCCESS) {
            if (err) *err = "dispatch_ptx: cuLaunchKernel failed with CUDA error " + std::to_string(static_cast<int>(res));
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = std::string("dispatch_ptx: ") + ex.what();
        return false;
    }
}

struct ImportedCudaBuffer {
    int device_index = -1;
    std::size_t size_bytes = 0;
    CUexternalMemory ext_mem = nullptr;
    CUdeviceptr dev_ptr = 0;
};

struct CudaExternalCache {
    std::mutex mu;
    std::unordered_map<std::uint64_t, ImportedCudaBuffer> by_id;
};

CudaExternalCache& cuda_external_cache() {
    static auto* cache = new CudaExternalCache();
    return *cache;
}

bool cuda_ext_can_import(int device_index, const std::uint8_t device_uuid[16]) {
    if (!device_uuid || device_index < 0 || !drv::has_external_memory()) return false;
    if (device_index >= device_count()) return false;
    CUdevice dev = 0;
    if (drv::cuDeviceGet(&dev, device_index) != CUDA_SUCCESS) return false;
    CUuuid uuid{};
    if (drv::cuDeviceGetUuid(&uuid, dev) != CUDA_SUCCESS) return false;
    return std::memcmp(uuid.bytes, device_uuid, 16) == 0;
}

bool get_or_import_cuda_buffer(int device_index, const interop::ExternalBufferHandle& ext,
                               CUdeviceptr& out_ptr, std::string* err) {
    if (ext.id == 0 || ext.size_bytes == 0 || !cuda_ext_can_import(device_index, ext.device_uuid)) {
        return false;
    }
    CudaExternalCache& cache = cuda_external_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_id.find(ext.id);
        if (it != cache.by_id.end()) {
            if (it->second.device_index == device_index && it->second.size_bytes == ext.size_bytes) {
                out_ptr = it->second.dev_ptr;
                return true;
            }
            return false;
        }
    }

    if (set_device(device_index) != CUDA_SUCCESS) return false;
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
    desc.size = static_cast<unsigned long long>(ext.size_bytes);
#if defined(_WIN32)
    if (!ext.win32_handle) return false;
    desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
    desc.handle.win32.handle = ext.win32_handle;
#else
    if (ext.fd < 0) return false;
    const int dupFd = ::dup(ext.fd);
    if (dupFd < 0) return false;
    desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    desc.handle.fd = dupFd;
#endif
    CUexternalMemory extMem = nullptr;
    if (drv::cuImportExternalMemory(&extMem, &desc) != CUDA_SUCCESS) {
#if !defined(_WIN32)
        ::close(dupFd);
#endif
        if (err) *err = "cuImportExternalMemory failed";
        return false;
    }

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bufDesc{};
    bufDesc.offset = 0;
    bufDesc.size = static_cast<unsigned long long>(ext.size_bytes);
    CUdeviceptr devPtr = 0;
    if (drv::cuExternalMemoryGetMappedBuffer(&devPtr, extMem, &bufDesc) != CUDA_SUCCESS) {
        (void)drv::cuDestroyExternalMemory(extMem);
        if (err) *err = "cuExternalMemoryGetMappedBuffer failed";
        return false;
    }

    std::lock_guard<std::mutex> lk(cache.mu);
    auto [it, inserted] = cache.by_id.emplace(
        ext.id, ImportedCudaBuffer{device_index, ext.size_bytes, extMem, devPtr});
    if (!inserted) {
        (void)drv::cuMemFree(devPtr);
        (void)drv::cuDestroyExternalMemory(extMem);
    }
    out_ptr = it->second.dev_ptr;
    return true;
}

bool cuda_ext_copy_to_tensor(int device_index, const interop::ExternalBufferHandle& ext,
                             std::size_t src_offset, Tensor& dst, std::size_t nbytes, std::string* err) {
    CUdeviceptr extPtr = 0;
    if (!get_or_import_cuda_buffer(device_index, ext, extPtr, err)) return false;
    if (set_device(device_index) != CUDA_SUCCESS) return false;
    CUstream stream = jit::resolve_stream(nullptr);
    const auto dstPtr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(dst.data));
    if (drv::cuMemcpyDtoDAsync(dstPtr, extPtr + src_offset, nbytes, stream) != CUDA_SUCCESS ||
        drv::cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        if (err) *err = "CUDA external D2D copy to tensor failed";
        return false;
    }
    return true;
}

bool cuda_ext_copy_from_tensor(int device_index, const Tensor& src,
                               const interop::ExternalBufferHandle& ext,
                               std::size_t dst_offset, std::size_t nbytes, std::string* err) {
    CUdeviceptr extPtr = 0;
    if (!get_or_import_cuda_buffer(device_index, ext, extPtr, err)) return false;
    if (set_device(device_index) != CUDA_SUCCESS) return false;
    CUstream stream = jit::resolve_stream(nullptr);
    const auto srcPtr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(src.data));
    if (drv::cuMemcpyDtoDAsync(extPtr + dst_offset, srcPtr, nbytes, stream) != CUDA_SUCCESS ||
        drv::cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        if (err) *err = "CUDA external D2D copy from tensor failed";
        return false;
    }
    return true;
}

void cuda_ext_release(std::uint64_t id) {
    ImportedCudaBuffer rec{};
    {
        CudaExternalCache& cache = cuda_external_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_id.find(id);
        if (it == cache.by_id.end()) return;
        rec = it->second;
        cache.by_id.erase(it);
    }
    if (set_device(rec.device_index) != CUDA_SUCCESS) return;
    (void)drv::cuCtxSynchronize();
    if (rec.dev_ptr) (void)drv::cuMemFree(rec.dev_ptr);
    if (rec.ext_mem) (void)drv::cuDestroyExternalMemory(rec.ext_mem);
}

bool cuda_ext_import_view(int device_index, const interop::ExternalBufferHandle& ext,
                          std::size_t byte_offset, int rows, int cols, Dtype dt,
                          Tensor& out_view, std::string* err) {
    CUdeviceptr extPtr = 0;
    if (!get_or_import_cuda_buffer(device_index, ext, extPtr, err)) return false;
    out_view = Tensor::view(Device::cuda(device_index),
                            reinterpret_cast<void*>(static_cast<std::uintptr_t>(extPtr + byte_offset)),
                            rows, cols, dt);
    return true;
}

} // namespace

void register_cuda_interop_backend() {
    interop::detail::register_cuda_interop_hooks(cuda_interop_available, cuda_interop_dispatch_ptx);
    interop::detail::register_cuda_external_hooks(
        cuda_ext_can_import, cuda_ext_copy_to_tensor, cuda_ext_copy_from_tensor, cuda_ext_release);
    interop::detail::register_cuda_external_view_hook(cuda_ext_import_view);
}

} // namespace brotensor::detail::cuda
