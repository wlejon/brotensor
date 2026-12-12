// Zero-copy SPIR-V compute interop on brotensor's Vulkan backend.
#include "brotensor/kernel_interop.h"
#include "brotensor/runtime.h"
#include "detail/device.h"
#include "detail/pipelines.h"

#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32) && !defined(__APPLE__)
#include <unistd.h>
#endif

namespace brotensor::detail::vulkan {

namespace {

constexpr std::uint32_t kInteropKeyBase = 0x60000000u;

struct InteropBlobKey {
    std::uint64_t word_hash = 0;
    std::size_t word_count = 0;
    std::string entry;

    bool operator==(const InteropBlobKey& o) const noexcept {
        return word_hash == o.word_hash && word_count == o.word_count && entry == o.entry;
    }
};

struct InteropBlobKeyHash {
    std::size_t operator()(const InteropBlobKey& k) const noexcept {
        std::uint64_t h = k.word_hash ^ (static_cast<std::uint64_t>(k.word_count) * 0x9e3779b97f4a7c15ULL);
        for (unsigned char c : k.entry) h = (h * 1099511628211ULL) ^ c;
        return static_cast<std::size_t>(h);
    }
};

struct InteropShaderEntry {
    std::uint32_t key_id = 0;
    std::string debug_name;
    std::string entry;
    std::vector<std::uint32_t> words;
};

struct InteropRegistry {
    std::mutex mu;
    std::unordered_map<InteropBlobKey, std::size_t, InteropBlobKeyHash> by_key;
    std::deque<InteropShaderEntry> entries;
};

InteropRegistry& interop_registry() {
    static auto* reg = new InteropRegistry();
    return *reg;
}

std::uint64_t fnv1a_words(const std::uint32_t* words, std::size_t count) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(words);
    const std::size_t nbytes = count * sizeof(std::uint32_t);
    for (std::size_t i = 0; i < nbytes; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

const InteropShaderEntry& intern_shader(const std::uint32_t* words, std::size_t nwords, const char* entry) {
    const std::string entry_str = (entry && *entry) ? entry : "main";
    const InteropBlobKey bk{fnv1a_words(words, nwords), nwords, entry_str};
    InteropRegistry& reg = interop_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_key.find(bk);
    if (it != reg.by_key.end()) {
        const InteropShaderEntry& existing = reg.entries[it->second];
        if (existing.words.size() == nwords &&
            std::memcmp(existing.words.data(), words, nwords * sizeof(std::uint32_t)) == 0) {
            return existing;
        }
    }
    const std::size_t idx = reg.entries.size();
    InteropShaderEntry e;
    e.key_id = kInteropKeyBase + static_cast<std::uint32_t>(idx);
    e.debug_name = "brotensor_interop_" + entry_str + "_" + std::to_string(idx);
    e.entry = entry_str;
    e.words.assign(words, words + nwords);
    reg.entries.push_back(std::move(e));
    reg.by_key.emplace(bk, idx);
    return reg.entries.back();
}

bool vk_interop_available(int device_index) {
    return device_index >= 0 && device_index < brotensor::vulkan_device_count() &&
           brotensor::is_available(Device::vulkan(device_index));
}

bool vk_interop_dispatch(int device_index, const brotensor::interop::SpirvDispatchDesc& desc, std::string* err) {
    if (!desc.words || desc.word_count < 5) {
        if (err) *err = "brotensor: interop dispatch requires valid SPIR-V words";
        return false;
    }
    if (desc.push_bytes > Pipelines::kMaxPushBytes || (desc.push_bytes % 4) != 0 ||
        (desc.push_bytes > 0 && !desc.push_data)) {
        if (err) *err = "brotensor: push constants must be a multiple of 4 bytes and at most 128 bytes";
        return false;
    }
    if (desc.groups[0] == 0 || desc.groups[1] == 0 || desc.groups[2] == 0) {
        return true;
    }
    if (desc.groups[0] > 65535 || desc.groups[1] > 65535 || desc.groups[2] > 65535) {
        if (err) *err = "brotensor: interop grid exceeds 65535 workgroups per axis";
        return false;
    }
    if (!vk_interop_available(device_index)) {
        if (err) *err = "brotensor: Vulkan device is not available";
        return false;
    }
    try {
        DeviceCtx& ctx = device(device_index);
        const InteropShaderEntry& entry = intern_shader(desc.words, desc.word_count, desc.entry_name);
        const ShaderBlob blob{entry.debug_name.c_str(), entry.words.data(), entry.words.size()};
        const std::uint32_t spec[3] = {
            desc.local_size[0] ? desc.local_size[0] : 1u,
            desc.local_size[1] ? desc.local_size[1] : 1u,
            desc.local_size[2] ? desc.local_size[2] : 1u,
        };
        const std::uint32_t nspec = desc.local_size_spec_constants ? 3u : 0u;
        const Kernel& k = ctx.pipelines().get_jit(entry.key_id, blob, entry.entry.c_str(), spec, nspec, 0);
        ctx.stream().dispatch(k.pipe, desc.push_data, desc.push_bytes, desc.groups[0], desc.groups[1], desc.groups[2]);
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool vk_interop_float64(int device_index) {
    const Instance& inst = Instance::get();
    return device_index >= 0 && device_index < inst.count() &&
           inst.phys(device_index).shader_float64;
}

void* vk_interop_uma_ptr(int device_index, const void* data, std::size_t nbytes) {
    if (!data || nbytes == 0) return nullptr;
    try {
        DeviceCtx* ctx = device_if_created(device_index);
        if (!ctx || !ctx->allocator().host_mapped()) return nullptr;
        ctx->stream().sync();
        const Span sp = ctx->allocator().resolve(addr(data), nbytes);
        return (sp.host && sp.coherent) ? sp.host : nullptr;
    } catch (...) {
        return nullptr;
    }
}

struct ImportedVkBuffer {
    int device_index = -1;
    std::size_t size_bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
};

struct VkExternalCache {
    std::mutex mu;
    std::unordered_map<std::uint64_t, ImportedVkBuffer> by_id;
};

VkExternalCache& vk_external_cache() {
    static auto* cache = new VkExternalCache();
    return *cache;
}

int pick_import_mem_type(const VkPhysicalDeviceMemoryProperties& mp, std::uint32_t bits) {
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            return static_cast<int>(i);
        }
    }
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (bits & (1u << i)) return static_cast<int>(i);
    }
    return -1;
}

bool vk_ext_can_import(int device_index, const std::uint8_t device_uuid[16]) {
    const Instance& inst = Instance::get();
    if (!device_uuid || device_index < 0 || device_index >= inst.count()) return false;
    const PhysInfo& pi = inst.phys(device_index);
    return pi.external_memory && std::memcmp(pi.device_uuid, device_uuid, 16) == 0;
}

bool get_or_import_vk_buffer(int device_index, const brotensor::interop::ExternalBufferHandle& ext,
                             VkBuffer& out_buf, VkDeviceAddress& out_addr, std::string* err) {
    if (ext.id == 0 || ext.size_bytes == 0 || !vk_ext_can_import(device_index, ext.device_uuid)) {
        return false;
    }
    VkExternalCache& cache = vk_external_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_id.find(ext.id);
        if (it != cache.by_id.end()) {
            if (it->second.device_index == device_index && it->second.size_bytes == ext.size_bytes) {
                out_buf = it->second.buffer;
                out_addr = it->second.addr;
                return true;
            }
            return false;
        }
    }

#if defined(__APPLE__)
    (void)err;
    return false;
#else
    try {
        DeviceCtx& ctx = device(device_index);
        if (!ctx.info().external_memory) return false;

        VkExternalMemoryBufferCreateInfo extInfo{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
#if defined(_WIN32)
        if (!ext.win32_handle) return false;
        extInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
        if (ext.fd < 0) return false;
        extInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &extInfo;
        bci.size = static_cast<VkDeviceSize>(ext.size_bytes);
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        if (ctx.fn().vkCreateBuffer(ctx.device(), &bci, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        ctx.fn().vkGetBufferMemoryRequirements(ctx.device(), buf, &req);
        const int memType = pick_import_mem_type(ctx.info().mem, req.memoryTypeBits);
        if (memType < 0 || req.size > static_cast<VkDeviceSize>(ext.size_bytes)) {
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            return false;
        }

        VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo dedInfo{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedInfo.buffer = buf;
        flagsInfo.pNext = &dedInfo;

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = static_cast<VkDeviceSize>(ext.size_bytes);
        mai.memoryTypeIndex = static_cast<std::uint32_t>(memType);

#if defined(_WIN32)
        VkImportMemoryWin32HandleInfoKHR impInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
        impInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        impInfo.handle = ext.win32_handle;
        impInfo.pNext = &flagsInfo;
        mai.pNext = &impInfo;
#else
        const int dupFd = ::dup(ext.fd);
        if (dupFd < 0) {
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            return false;
        }
        VkImportMemoryFdInfoKHR impInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        impInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        impInfo.fd = dupFd;
        impInfo.pNext = &flagsInfo;
        mai.pNext = &impInfo;
#endif
        VkDeviceMemory mem = VK_NULL_HANDLE;
        const VkResult ar = ctx.fn().vkAllocateMemory(ctx.device(), &mai, nullptr, &mem);
        if (ar != VK_SUCCESS) {
#if !defined(_WIN32)
            ::close(dupFd);
#endif
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            return false;
        }
        if (ctx.fn().vkBindBufferMemory(ctx.device(), buf, mem, 0) != VK_SUCCESS) {
            ctx.fn().vkFreeMemory(ctx.device(), mem, nullptr);
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            return false;
        }

        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = buf;
        const VkDeviceAddress bda = ctx.fn().vkGetBufferDeviceAddress(ctx.device(), &bdai);
        if (bda == 0) {
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            ctx.fn().vkFreeMemory(ctx.device(), mem, nullptr);
            return false;
        }

        std::lock_guard<std::mutex> lk(cache.mu);
        auto [it, inserted] = cache.by_id.emplace(
            ext.id, ImportedVkBuffer{device_index, ext.size_bytes, buf, mem, bda});
        if (!inserted) {
            ctx.fn().vkDestroyBuffer(ctx.device(), buf, nullptr);
            ctx.fn().vkFreeMemory(ctx.device(), mem, nullptr);
        } else {
            ctx.allocator().register_external(buf, bda, static_cast<VkDeviceSize>(ext.size_bytes));
        }
        out_buf = it->second.buffer;
        out_addr = it->second.addr;
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
#endif
}

bool vk_ext_copy_to_tensor(int device_index, const brotensor::interop::ExternalBufferHandle& ext,
                           std::size_t src_offset, Tensor& dst, std::size_t nbytes, std::string* err) {
    VkBuffer extBuf = VK_NULL_HANDLE;
    VkDeviceAddress extAddr = 0;
    if (!get_or_import_vk_buffer(device_index, ext, extBuf, extAddr, err)) return false;
    try {
        DeviceCtx& ctx = device(device_index);
        const Span dstSpan = ctx.allocator().resolve(addr(dst.data), nbytes);
        ctx.stream().copy(extBuf, static_cast<VkDeviceSize>(src_offset), dstSpan.buf, dstSpan.offset,
                          static_cast<VkDeviceSize>(nbytes));
        ctx.stream().sync();
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool vk_ext_copy_from_tensor(int device_index, const Tensor& src,
                             const brotensor::interop::ExternalBufferHandle& ext,
                             std::size_t dst_offset, std::size_t nbytes, std::string* err) {
    VkBuffer extBuf = VK_NULL_HANDLE;
    VkDeviceAddress extAddr = 0;
    if (!get_or_import_vk_buffer(device_index, ext, extBuf, extAddr, err)) return false;
    try {
        DeviceCtx& ctx = device(device_index);
        const Span srcSpan = ctx.allocator().resolve(addr(src.data), nbytes);
        ctx.stream().copy(srcSpan.buf, srcSpan.offset, extBuf, static_cast<VkDeviceSize>(dst_offset),
                          static_cast<VkDeviceSize>(nbytes));
        ctx.stream().sync();
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool vk_ext_import_view(int device_index, const brotensor::interop::ExternalBufferHandle& ext,
                        std::size_t byte_offset, int rows, int cols, Dtype dt,
                        Tensor& out_view, std::string* err) {
    VkBuffer extBuf = VK_NULL_HANDLE;
    VkDeviceAddress extAddr = 0;
    if (!get_or_import_vk_buffer(device_index, ext, extBuf, extAddr, err)) return false;
    out_view = Tensor::view(Device::vulkan(device_index),
                            reinterpret_cast<void*>(static_cast<std::uintptr_t>(extAddr + byte_offset)),
                            rows, cols, dt);
    return true;
}

void vk_ext_release(std::uint64_t id) {
    ImportedVkBuffer rec{};
    {
        VkExternalCache& cache = vk_external_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.by_id.find(id);
        if (it == cache.by_id.end()) return;
        rec = it->second;
        cache.by_id.erase(it);
    }
    DeviceCtx* ctx = device_if_created(rec.device_index);
    if (!ctx) return;
    ctx->stream().sync();
    if (rec.addr) ctx->allocator().unregister_external(rec.addr);
    if (rec.buffer) ctx->fn().vkDestroyBuffer(ctx->device(), rec.buffer, nullptr);
    if (rec.memory) ctx->fn().vkFreeMemory(ctx->device(), rec.memory, nullptr);
}

struct VulkanInteropRegistrar {
    VulkanInteropRegistrar() {
        brotensor::interop::detail::register_vulkan_interop_hooks(vk_interop_available, vk_interop_dispatch);
        brotensor::interop::detail::register_vulkan_float64_hook(vk_interop_float64);
        brotensor::interop::detail::register_vulkan_external_hooks(
            vk_interop_uma_ptr, vk_ext_can_import, vk_ext_copy_to_tensor, vk_ext_copy_from_tensor, vk_ext_release);
        brotensor::interop::detail::register_vulkan_external_view_hook(vk_ext_import_view);
    }
} g_vulkan_interop_registrar;

} // namespace

} // namespace brotensor::detail::vulkan
