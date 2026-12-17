#pragma once

#include "tensor.h"

#include <string>
#include <vector>

namespace brotensor {

// ─── Backend lifecycle ─────────────────────────────────────────────────────
//
// Idempotent. Probes available backends and registers them. Safe to call
// repeatedly. The CPU backend self-registers at static-init time, so it is
// always available even if `init()` is never called; `init()` is responsible
// for the CUDA / Metal driver probes that need explicit invocation.
//
// If init() is never called, CPU is the only available backend.
void init();

// Joins the CPU backend's background worker threads. Call this
// deterministically as part of your own process/engine shutdown sequence,
// before returning from main() — worker threads are otherwise daemon
// threads that live until the pool's Meyers-singleton destructor runs
// during the process's static-destruction phase, by which point every
// other thread has already been suspended by the OS. A worker suspended
// mid-op while holding some global lock (e.g. the Debug CRT's
// iterator-checking mutex) can deadlock the main thread's own exit-time
// destructors waiting on that same lock forever. Idempotent; safe to call
// even if init() was never called or no CPU work ever ran.
void shutdown();

// ─── Default-device policy ─────────────────────────────────────────────────

// Returns the device the next zeros/empty/from_host call will land on.
// Default policy: best available — CUDA > Metal > Vulkan > CPU. Override it
// with set_default_device(d), a DeviceScope, or the BROTENSOR_DEFAULT_DEVICE
// environment variable ("cpu", "cuda", "metal", "vulkan" / "vk", each
// optionally ":<index>").
Device default_device();

// Globally override the default device. Throws std::runtime_error if `d` is
// not currently registered. Affects every thread that doesn't have an
// active DeviceScope.
void set_default_device(Device d);

// Number of probed CUDA devices (0 if CUDA not compiled in or no CUDA GPU found).
int cuda_device_count();

// Number of probed Vulkan devices (0 if the Vulkan backend is not compiled in,
// there is no Vulkan loader, or no device qualifies; see docs/vulkan.md).
int vulkan_device_count();

// Backends actually registered in this binary at runtime. CPU is always
// present; CUDA / Metal / Vulkan appear only if their backend was both compiled
// in and successfully probed by init().
//
// Device::CUDA on a machine without CUDA: these two report the hardware truth
// (is_available(Device::CUDA) is false), while every call below that *acts*
// on a device — set_default_device, DeviceScope, sync, the memory queries,
// the tensor factories — takes Device::cuda(i) as the GPU that is there
// (Device::Metal, else Device::vulkan(i)). The rule is written out once, at
// detail::resolve_device_alias (detail/dispatch.h).
std::vector<Device> available_devices();
bool is_available(Device);

// ─── Compute-precision policy ──────────────────────────────────────────────
//
// The dtype a backend computes in: FP32 on the CPU backend (CPU is FP32-only
// by design), FP16 on a GPU backend (where the half-precision kernels pay for
// themselves). Derived from default_device(), so it tracks set_default_device()
// and any active DeviceScope. This is the single decision point a model loader
// uses to pick the dtype it uploads weights at.
Dtype compute_dtype();
Dtype compute_dtype(Device d);

// Thread-local scope override. Default device for tensor construction
// inside the scope is `d`. Restored on destruction. Throws on construction
// if `d` is not currently registered.
class DeviceScope {
    Device prev_;
public:
    explicit DeviceScope(Device d);
    ~DeviceScope();

    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    DeviceScope(DeviceScope&&) = delete;
    DeviceScope& operator=(DeviceScope&&) = delete;
};

// ─── Synchronisation ───────────────────────────────────────────────────────
//
// Wait for pending work on a backend to drain. No-op on CPU. Throws
// std::runtime_error if `d` isn't registered.
void sync(Device d);

// Sync every registered backend.
void sync_all();

// True when the work queued on `d`'s current stream has finished; never
// waits. A host loop that must keep doing small host work (feeding audio)
// while a long evaluation runs polls this instead of blocking in sync(). A
// backend that cannot ask syncs and answers true; CPU is always idle.
bool idle(Device d);

// ─── Side streams ──────────────────────────────────────────────────────────
//
// While a SideStream lives, the calling thread's GPU work on `d` runs on a
// stream of its own, at the backend's lowest priority, that neither waits for
// other threads' work nor holds it up. Without one, every thread's work on a
// CUDA device shares the legacy default stream and runs strictly in order, so
// a long background job (stem separation) stalls a real-time one (a music
// stream) until it ends. Reads to the host wait for this thread's own work
// only. The destructor waits for the side stream's work and puts the
// thread's previous stream back. A no-op on backends without streams (CPU,
// Metal, Vulkan).
class SideStream {
    void* state_ = nullptr;
    DeviceType type_ = DeviceType::CPU;
public:
    explicit SideStream(Device d);
    ~SideStream();

    SideStream(const SideStream&) = delete;
    SideStream& operator=(const SideStream&) = delete;
    SideStream(SideStream&&) = delete;
    SideStream& operator=(SideStream&&) = delete;
};

// ─── Memory ────────────────────────────────────────────────────────────────
//
// Device-wide free/total memory in bytes for `d` (e.g. cudaMemGetInfo).
// Returns false — leaving the outputs untouched — when the backend is not
// registered or cannot report (CPU always returns false).
bool device_mem_info(Device d, std::size_t& free_bytes,
                     std::size_t& total_bytes);

// Per-device brotensor live allocation telemetry (exact bytes owned by live
// Tensor instances, high-water peak, live tensor count, cumulative allocs).
struct MemoryStats {
    std::uint64_t live_bytes   = 0;
    std::uint64_t peak_bytes   = 0;
    std::uint64_t live_count   = 0;
    std::uint64_t total_allocs = 0;
};
MemoryStats memory_stats(Device d);
void reset_peak_memory_stats(Device d);

// Return the backend allocator's cached-but-unused memory to the driver,
// keeping at most `keep_bytes` cached. Synchronizes the device first so
// stream-ordered frees are actually reclaimable. Use between pipeline phases
// with very different scratch shapes: cached blocks count against device
// residency, and on Windows (WDDM) sustained near-full commit makes the OS
// demote large resident allocations to shared memory — which silently turns
// weight reads into PCIe traffic. Returns false when the backend is not
// registered or has no trimmable allocator (CPU always returns false).
bool device_mem_trim(Device d, std::size_t keep_bytes = 0);

// The device's human-readable product name (e.g. cudaDeviceProp.name, "NVIDIA
// GeForce RTX 4090") — distinct from device_name(), which is the backend kind
// ("cuda"/"metal"/"cpu"). Returns "" when the backend is not registered or
// cannot report (CPU always returns "").
std::string device_product_name(Device d);

// ─── Errors ────────────────────────────────────────────────────────────────
//
// Backend impls throw plain std::runtime_error with a readable
// "brotensor: <op>: <reason>" message for op precondition / dispatch
// failures. No named exception type for now — kept as std::runtime_error
// for ABI continuity and to avoid a public error-type hierarchy.

} // namespace brotensor
