#include "vk_profile.h"

#include "../profile_report.h"
#include "detail/device.h"

#include <chrono>
#include <mutex>

namespace brotensor::detail::vulkan::prof {

namespace rep = ::brotensor::detail::prof;

namespace {

using Clock = std::chrono::steady_clock;

std::mutex g_mu;
bool g_active = false;
Clock::time_point g_t0;

constexpr int kMaxDevices = 16;

}  // namespace

void session_begin() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_active = true;
    for (int i = 0; i < kMaxDevices; ++i) {
        if (DeviceCtx* d = device_if_created(i)) d->stream().prof_begin();
    }
    g_t0 = Clock::now();
}

void device_created(DeviceCtx& d) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_active) d.stream().prof_begin();
}

std::string session_end(int iterations) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_active) return {};
    g_active = false;
    const double host_span_ms = std::chrono::duration<double, std::milli>(Clock::now() - g_t0).count();
    const double it = iterations > 0 ? static_cast<double>(iterations) : 1.0;
    std::string out;
    for (int i = 0; i < kMaxDevices; ++i) {
        DeviceCtx* d = device_if_created(i);
        if (!d) continue;
        std::uint64_t dropped = 0;
        std::vector<Stream::ProfRec> recs = d->stream().prof_end(dropped);
        if (recs.empty()) {
            if (d->info().timestamp_bits == 0) {
                rep::appendf(out, "  Vulkan %s: its queue has no timestamps; not profiled\n",
                             d->info().name.c_str());
            }
            continue;
        }
        const auto names = d->pipelines().names();
        std::vector<rep::Activity> acts;
        acts.reserve(recs.size());
        std::uint64_t commands = 0, graphs = 0;
        for (const Stream::ProfRec& r : recs) {
            rep::Activity& a = acts.emplace_back();
            if (r.pipe) {
                auto n = names.find(r.pipe);
                a.name = n != names.end() ? n->second : "dispatch";
            } else if (std::string(r.kind) == "graph") {
                a.name = "graph replay";
            } else {
                a.name = r.kind;
            }
            a.start_ns = r.start_ns;
            a.end_ns = r.end_ns;
            if (r.bytes > 0) {
                a.has_work = true;
                a.bytes = r.bytes;
            }
            if (std::string(r.kind) == "graph") ++graphs;
            else ++commands;
        }
        std::string head;
        rep::appendf(head, "  device   Vulkan %d: %s (%s)\n", i, d->info().name.c_str(), d->info().driver.c_str());
        std::string host;
        rep::appendf(host, "  host     span %.3f ms; %.0f commands timed, %.0f graph launches (one row each)",
                     host_span_ms / it, static_cast<double>(commands) / it, static_cast<double>(graphs) / it);
        if (dropped) rep::appendf(host, "; %llu commands past the query pool untimed",
                                  static_cast<unsigned long long>(dropped));
        host += "\n";
        out += rep::render(head, host, std::move(acts), rep::Peaks{}, iterations);
    }
    return out;
}

}  // namespace brotensor::detail::vulkan::prof
