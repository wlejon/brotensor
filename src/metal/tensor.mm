// Metal AllocVTable + the pointer→MTLBuffer pool.
//
// All brotensor::Tensor allocation / freeing / memcpy / zero / sync on the
// Metal device routes through `metal_alloc_table()` (see
// <brotensor/detail/dispatch.h>); register.mm pairs it with the Metal
// OpsVTable and hands the pair to the dispatcher.
//
// The old split `GpuTensor` type — its ctor/dtor, upload/download free
// functions, and the host-side fp16 bit-conversion helpers — is gone. The
// unified `brotensor::Tensor` in src/tensor.cpp subsumes all of them; the
// conversion helpers moved there too.

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

#include "mtl_mir_cache.h"

#import "internal.h"

#include <cstddef>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace brotensor {

// ─── Pointer → MTLBuffer pool ──────────────────────────────────────────────
//
// brotensor::Tensor stores only an opaque `void* data`. On Metal we allocate
// MTLBuffers with shared storage (unified memory on Apple Silicon) and use
// `[buf contents]` as the `data` pointer. To free the buffer when the Tensor
// is destroyed — and to recover the MTLBuffer when an op needs to bind it —
// we keep a global pointer→buffer map. Views into an existing buffer (a
// non-owning Tensor whose data points partway into a pooled allocation) are
// resolved by the range scan in pool_lookup / pool_lookup_offset.

namespace metal_impl {

namespace {
struct Pool {
    std::mutex mu;
    std::unordered_map<const void*, void*> map; // void* holds an Obj-C +1 retain
};
Pool& pool() { static Pool p; return p; }
} // namespace

void pool_register(void* data_ptr, id<MTLBuffer> buf) {
    if (!data_ptr || !buf) return;
    auto& P = pool();
    void* retained = (__bridge_retained void*)buf;
    std::lock_guard<std::mutex> lk(P.mu);
    auto it = P.map.find(data_ptr);
    if (it != P.map.end()) {
        id<MTLBuffer> prior = (__bridge_transfer id<MTLBuffer>)it->second;
        (void)prior;
        it->second = retained;
    } else {
        P.map.emplace(data_ptr, retained);
    }
}

id<MTLBuffer> pool_lookup(const void* data_ptr) {
    if (!data_ptr) return nil;
    auto& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    auto it = P.map.find(data_ptr);
    if (it != P.map.end()) {
        return (__bridge id<MTLBuffer>)it->second;
    }
    const auto* p = static_cast<const char*>(data_ptr);
    for (const auto& kv : P.map) {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)kv.second;
        const char* base = static_cast<const char*>([buf contents]);
        const char* end  = base + [buf length];
        if (p >= base && p < end) {
            return buf;
        }
    }
    return nil;
}

NSUInteger pool_lookup_offset(const void* data_ptr) {
    if (!data_ptr) return 0;
    auto& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    auto it = P.map.find(data_ptr);
    if (it != P.map.end()) return 0;
    const auto* p = static_cast<const char*>(data_ptr);
    for (const auto& kv : P.map) {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)kv.second;
        const char* base = static_cast<const char*>([buf contents]);
        const char* end  = base + [buf length];
        if (p >= base && p < end) {
            return static_cast<NSUInteger>(p - base);
        }
    }
    return 0;
}

id<MTLBuffer> pool_require(const void* p, NSUInteger& ofs,
                           const char* op, const char* name) {
    ofs = 0;
    if (!p) return nil;
    id<MTLBuffer> b = pool_lookup(p);
    if (!b) {
        throw std::runtime_error(std::string("brotensor: ") + op + ": " + name +
                                 " is not a Metal device pointer");
    }
    ofs = pool_lookup_offset(p);
    return b;
}

void pool_release(void* data_ptr) {
    if (!data_ptr) return;
    auto& P = pool();
    void* retained = nullptr;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        auto it = P.map.find(data_ptr);
        if (it == P.map.end()) return;
        retained = it->second;
        P.map.erase(it);
    }
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)retained;
    (void)buf;
}

} // namespace metal_impl

// ─── Metal AllocVTable ─────────────────────────────────────────────────────

namespace detail::metal {

void* metal_alloc(std::size_t bytes, int) {
    if (bytes == 0) return nullptr;
    ::brotensor::cuda_init();
    @autoreleasepool {
        id<MTLBuffer> buf = [metal_impl::device()
            newBufferWithLength:bytes
                        options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("Metal: failed to allocate MTLBuffer");
        }
        void* p = [buf contents];
        metal_impl::pool_register(p, buf);
        return p;
    }
}

void metal_free(void* ptr, int) {
    if (ptr) metal_impl::pool_release(ptr);
}

// Apple Silicon unified memory: an MTLBuffer's contents pointer is directly
// host-addressable, so every transfer direction is a plain memcpy. Ops submit
// command buffers asynchronously (see metal_impl::submit), so each transfer
// flushes first: a device->host read must observe completed GPU writes, and a
// host write must not race a kernel still reading or writing the same buffer.
void metal_memcpy_h2d(void* dst, const void* src, std::size_t n, int) {
    if (!n) return;
    metal_impl::flush();
    std::memcpy(dst, src, n);
}
void metal_memcpy_d2h(void* dst, const void* src, std::size_t n, int) {
    if (!n) return;
    metal_impl::flush();
    std::memcpy(dst, src, n);
}
// A blit on the stream, ordered after the kernels already recorded, like a
// device copy on CUDA and Vulkan. Pointers outside the pool (host memory a
// caller wraps) fall back to a synchronous CPU copy.
void metal_memcpy_d2d(void* dst, const void* src, std::size_t n, int) {
    if (!n || dst == src) return;
    @autoreleasepool {
        id<MTLBuffer> bs = metal_impl::pool_lookup(src);
        id<MTLBuffer> bd = metal_impl::pool_lookup(dst);
        if (!bs || !bd) {
            metal_impl::flush();
            std::memcpy(dst, src, n);
            return;
        }
        const NSUInteger os = metal_impl::pool_lookup_offset(src);
        const NSUInteger od = metal_impl::pool_lookup_offset(dst);
        id<MTLCommandBuffer> cmd = metal_impl::new_command_buffer();
        id<MTLBlitCommandEncoder> blit = metal_impl::blit_encoder(cmd, "copy", 2.0 * static_cast<double>(n));
        [blit copyFromBuffer:bs sourceOffset:os toBuffer:bd destinationOffset:od size:n];
        [blit endEncoding];
        metal_impl::submit(cmd);
    }
}
void metal_memcpy_peer(void* dst, int, const void* src, int, std::size_t n) {
    if (!n) return;
    metal_impl::flush();
    std::memcpy(dst, src, n);
}

void metal_memset_zero(void* dst, std::size_t n, int) {
    if (!n) return;
    @autoreleasepool {
        NSUInteger ofs = 0;
        id<MTLBuffer> buf = metal_impl::pool_lookup(dst);
        if (!buf) {
            metal_impl::flush();
            std::memset(dst, 0, n);
            return;
        }
        ofs = metal_impl::pool_lookup_offset(dst);
        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(dst);
        const std::uintptr_t lo = std::min<std::uintptr_t>((a + 3u) & ~std::uintptr_t(3u), a + n);
        const std::uintptr_t hi = std::max<std::uintptr_t>((a + n) & ~std::uintptr_t(3u), lo);
        auto fill_edges = [&](std::uintptr_t from, std::uintptr_t to) {
            if (to <= from) return;
            const std::uint32_t len = static_cast<std::uint32_t>(to - from);
            const MirKernel mk = mir_kernel({MirKind::FillBytes, 0});
            mir_dispatch_fill(mk, mir_groups_1d(len, 1, 64), "memset_zero",
                              reinterpret_cast<const void*>(from), len, 0u);
        };
        fill_edges(a, lo);
        if (hi > lo) {
            id<MTLCommandBuffer> cmd = metal_impl::new_command_buffer();
            id<MTLBlitCommandEncoder> blit =
                metal_impl::blit_encoder(cmd, "fill", static_cast<double>(hi - lo));
            [blit fillBuffer:buf range:NSMakeRange(ofs + (lo - a), hi - lo) value:0];
            [blit endEncoding];
            metal_impl::submit(cmd);
        }
        fill_edges(hi, a + n);
    }
}

// Drain the asynchronous submission queue — wait on the most recent pending
// command buffer, which (serial queue) implies all earlier ones are done.
void metal_sync(int) { metal_impl::flush(); }

bool metal_mem_info(std::size_t* free_bytes, std::size_t* total_bytes, int) {
    @autoreleasepool {
        id<MTLDevice> dev = metal_impl::device();
        if (!dev) return false;
        uint64_t allocated = [dev currentAllocatedSize];
        uint64_t total = [dev recommendedMaxWorkingSetSize];
        if (free_bytes)  *free_bytes  = (total > allocated) ? (total - allocated) : 0;
        if (total_bytes) *total_bytes = total;
        return true;
    }
}

bool metal_device_name(char* out, std::size_t cap, int) {
    if (!out || cap == 0) return false;
    @autoreleasepool {
        id<MTLDevice> dev = metal_impl::device();
        if (!dev) return false;
        const char* name = [[dev name] UTF8String];
        if (!name) return false;
        std::snprintf(out, cap, "%s", name);
        return true;
    }
}

const ::brotensor::detail::AllocVTable& metal_alloc_table() {
    static const ::brotensor::detail::AllocVTable t = {
        &metal_alloc,
        &metal_free,
        &metal_memcpy_h2d,
        &metal_memcpy_d2h,
        &metal_memcpy_d2d,
        &metal_memcpy_peer,
        &metal_memset_zero,
        &metal_sync,
        &metal_mem_info,
        nullptr, // mem_trim
        &metal_device_name,
    };
    return t;
}

} // namespace detail::metal

} // namespace brotensor
