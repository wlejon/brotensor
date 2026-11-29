// Metal profiling: timestamp counter samples at each op's pass boundaries
// (mtl_profile.h).

#include "mtl_profile.h"

#include "../profile_report.h"

#import "internal.h"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace brotensor::detail::metal::prof {

namespace rep = ::brotensor::detail::prof;

namespace {

using Clock = std::chrono::steady_clock;

// A counter sample buffer holds at most 32 KB: 4096 timestamps.
constexpr NSUInteger kSamplesPerBuffer = 4096;

struct Rec {
    std::string name;
    double bytes = 0.0;
    std::uint32_t buffer = 0;
    std::uint32_t index = 0;   // its start sample; the end is index + 1
};

struct State {
    std::mutex mu;
    bool active = false;
    bool supported = false;
    id<MTLCounterSet> timestamps = nil;
    NSMutableArray<id<MTLCounterSampleBuffer>>* buffers = nil;
    NSUInteger used = 0;            // samples taken in the last buffer
    std::vector<Rec> recs;
    std::uint64_t dropped = 0;
    std::string buffer_error;       // why a sample buffer could not be made
    MTLTimestamp gpu0 = 0;
    Clock::time_point host0;
};

State& state() {
    static State* s = new State;
    return *s;
}

// The next two samples, in a fresh buffer when the last is full; false when
// no buffer can be made.
bool take_slot(State& s, std::uint32_t& buffer, std::uint32_t& index) {
    if (s.buffers.count == 0 || s.used + 2 > kSamplesPerBuffer) {
        MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = s.timestamps;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = kSamplesPerBuffer;
        NSError* err = nil;
        id<MTLCounterSampleBuffer> b = [metal_impl::device() newCounterSampleBufferWithDescriptor:d error:&err];
        if (!b) {
            if (s.buffer_error.empty()) {
                s.buffer_error = err ? err.localizedDescription.UTF8String : "no reason given";
            }
            return false;
        }
        [s.buffers addObject:b];
        s.used = 0;
    }
    buffer = static_cast<std::uint32_t>(s.buffers.count - 1);
    index = static_cast<std::uint32_t>(s.used);
    s.used += 2;
    return true;
}

}  // namespace

void session_begin() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.recs.clear();
    s.dropped = 0;
    s.buffer_error.clear();
    s.buffers = [NSMutableArray array];
    s.used = 0;
    s.supported = false;
    id<MTLDevice> dev = nil;
    try {
        dev = metal_impl::device();
    } catch (...) {
        dev = nil;
    }
    if (dev && [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> cs in dev.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) s.timestamps = cs;
        }
        s.supported = s.timestamps != nil;
    }
    if (s.supported) {
        MTLTimestamp cpu = 0;
        [dev sampleTimestamps:&cpu gpuTimestamp:&s.gpu0];
    }
    s.host0 = Clock::now();
    s.active = true;
}

std::string session_end(int iterations) {
    State& s = state();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.active) return {};
        s.active = false;
    }
    metal_impl::flush();   // every timed pass has run
    std::lock_guard<std::mutex> lk(s.mu);
    const Clock::time_point host1 = Clock::now();
    const double it = iterations > 0 ? static_cast<double>(iterations) : 1.0;
    if (!s.supported) return "  Metal: the device does not sample timestamps at pass boundaries; not profiled\n";
    if (s.recs.empty()) {
        if (!s.dropped) return {};
        return "  Metal: " + std::to_string(s.dropped) + " passes untimed: no counter sample buffer (" +
               s.buffer_error + ")\n";
    }
    id<MTLDevice> dev = metal_impl::device();
    MTLTimestamp cpu = 0, gpu1 = 0;
    [dev sampleTimestamps:&cpu gpuTimestamp:&gpu1];
    const double host_ns = std::chrono::duration<double, std::nano>(host1 - s.host0).count();
    const double ns_per_tick = gpu1 > s.gpu0 ? host_ns / static_cast<double>(gpu1 - s.gpu0) : 1.0;

    std::vector<const MTLCounterResultTimestamp*> samples(s.buffers.count, nullptr);
    std::vector<NSData*> keep(s.buffers.count, nil);
    for (NSUInteger b = 0; b < s.buffers.count; ++b) {
        const NSUInteger n = b + 1 == s.buffers.count ? s.used : kSamplesPerBuffer;
        keep[b] = [s.buffers[b] resolveCounterRange:NSMakeRange(0, n)];
        if (keep[b]) samples[b] = static_cast<const MTLCounterResultTimestamp*>(keep[b].bytes);
    }
    std::vector<rep::Activity> acts;
    acts.reserve(s.recs.size());
    std::uint64_t unresolved = 0;
    for (const Rec& r : s.recs) {
        const MTLCounterResultTimestamp* ts = samples[r.buffer];
        if (!ts) { ++unresolved; continue; }
        const std::uint64_t t0 = ts[r.index].timestamp, t1 = ts[r.index + 1].timestamp;
        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t0 < s.gpu0 || t1 < t0) {
            ++unresolved;
            continue;
        }
        rep::Activity& a = acts.emplace_back();
        a.name = r.name;
        a.start_ns = static_cast<std::uint64_t>(static_cast<double>(t0 - s.gpu0) * ns_per_tick);
        a.end_ns = static_cast<std::uint64_t>(static_cast<double>(t1 - s.gpu0) * ns_per_tick);
        if (r.bytes > 0) {
            a.has_work = true;
            a.bytes = r.bytes;
        }
    }
    std::string head;
    rep::appendf(head, "  device   Metal: %s\n", dev.name.UTF8String);
    std::string host;
    rep::appendf(host, "  host     span %.3f ms; %.0f passes timed", host_ns * 1e-6 / it,
                 static_cast<double>(acts.size()) / it);
    if (unresolved) rep::appendf(host, "; %llu without valid samples", static_cast<unsigned long long>(unresolved));
    if (s.dropped) rep::appendf(host, "; %llu untimed (no sample buffer)", static_cast<unsigned long long>(s.dropped));
    host += "\n";
    s.recs.clear();
    s.buffers = nil;
    return rep::render(head, host, std::move(acts), rep::Peaks{}, iterations);
}

}  // namespace brotensor::detail::metal::prof

namespace brotensor::metal_impl {

namespace dp = ::brotensor::detail::metal::prof;

id<MTLComputeCommandEncoder> compute_encoder(id<MTLCommandBuffer> cmd, const char* name) {
    dp::State& s = dp::state();
    std::lock_guard<std::mutex> lk(s.mu);
    std::uint32_t b = 0, i = 0;
    if (!s.active || !s.supported) return [cmd computeCommandEncoder];
    if (!dp::take_slot(s, b, i)) {
        ++s.dropped;
        return [cmd computeCommandEncoder];
    }
    MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer = s.buffers[b];
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
    s.recs.push_back({name ? name : "?", 0.0, b, i});
    return [cmd computeCommandEncoderWithDescriptor:d];
}

id<MTLBlitCommandEncoder> blit_encoder(id<MTLCommandBuffer> cmd, const char* name, double bytes) {
    dp::State& s = dp::state();
    std::lock_guard<std::mutex> lk(s.mu);
    std::uint32_t b = 0, i = 0;
    if (!s.active || !s.supported) return [cmd blitCommandEncoder];
    if (!dp::take_slot(s, b, i)) {
        ++s.dropped;
        return [cmd blitCommandEncoder];
    }
    MTLBlitPassDescriptor* d = [MTLBlitPassDescriptor blitPassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer = s.buffers[b];
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
    s.recs.push_back({name ? name : "?", bytes, b, i});
    return [cmd blitCommandEncoderWithDescriptor:d];
}

}  // namespace brotensor::metal_impl
