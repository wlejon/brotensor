#include <brotensor/runtime.h>
#include <brotensor/detail/dispatch.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace brotensor {

namespace {

struct DevKeyHash {
    std::size_t operator()(Device d) const noexcept {
        return (static_cast<std::size_t>(d.type) << 16) ^ static_cast<std::size_t>(d.index);
    }
};

struct DevCounters {
    std::atomic<std::uint64_t> live_bytes{0};
    std::atomic<std::uint64_t> peak_bytes{0};
    std::atomic<std::uint64_t> live_count{0};
    std::atomic<std::uint64_t> total_allocs{0};
};

struct StatsRegistry {
    std::mutex mu;
    std::unordered_map<Device, DevCounters*, DevKeyHash> map;

    DevCounters& get(Device d) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(d);
        if (it != map.end()) return *it->second;
        auto* c = new DevCounters();
        map.emplace(d, c);
        return *c;
    }
};

// Never destroyed: a tensor held by a static is freed as the process exits, and
// is still counted then.
StatsRegistry& registry() {
    static StatsRegistry* r = new StatsRegistry();
    return *r;
}

}  // namespace

namespace detail {

void note_tensor_alloc(Device d, std::size_t bytes) {
    if (bytes == 0) return;
    DevCounters& c = registry().get(d);
    c.total_allocs.fetch_add(1, std::memory_order_relaxed);
    c.live_count.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t cur = c.live_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    std::uint64_t prev = c.peak_bytes.load(std::memory_order_relaxed);
    while (cur > prev && !c.peak_bytes.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {
    }
}

void note_tensor_free(Device d, std::size_t bytes) {
    if (bytes == 0) return;
    DevCounters& c = registry().get(d);
    const std::uint64_t cur_cnt = c.live_count.load(std::memory_order_relaxed);
    if (cur_cnt > 0) c.live_count.fetch_sub(1, std::memory_order_relaxed);
    const std::uint64_t cur_b = c.live_bytes.load(std::memory_order_relaxed);
    if (cur_b >= bytes) {
        c.live_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    } else {
        c.live_bytes.store(0, std::memory_order_relaxed);
    }
}

}  // namespace detail

MemoryStats memory_stats(Device d) {
    init();
    d = detail::resolve_device_alias(d);
    DevCounters& c = registry().get(d);
    MemoryStats out;
    out.live_bytes   = c.live_bytes.load(std::memory_order_relaxed);
    out.peak_bytes   = c.peak_bytes.load(std::memory_order_relaxed);
    out.live_count   = c.live_count.load(std::memory_order_relaxed);
    out.total_allocs = c.total_allocs.load(std::memory_order_relaxed);
    return out;
}

void reset_peak_memory_stats(Device d) {
    init();
    d = detail::resolve_device_alias(d);
    DevCounters& c = registry().get(d);
    c.peak_bytes.store(c.live_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

uint8_t fp32_to_fp8_e5m2_bits(float v) {
    const uint16_t h = fp32_to_fp16_bits(v);
    const uint16_t exp = (h >> 10) & 0x1fu;
    const uint16_t mant = h & 0x3ffu;
    if (exp == 0x1fu) {
        // Inf stays Inf (0x7c), NaN stays NaN (0x7e)
        return static_cast<uint8_t>((h >> 8) | (mant != 0 ? 0x02u : 0u));
    }
    // Round-to-nearest-even from 10-bit FP16 mantissa to 2-bit E5M2 mantissa (shift 8).
    const uint16_t sign = h & 0x8000u;
    const uint16_t mag = h & 0x7fffu;
    const uint16_t round_bias = 0x7fu + ((mag >> 8) & 1u);
    uint32_t rounded = static_cast<uint32_t>(mag) + round_bias;
    if (rounded >= 0x7c00u) rounded = 0x7b00u;  // saturate to max finite 57344
    return static_cast<uint8_t>((sign | rounded) >> 8);
}

}  // namespace brotensor
