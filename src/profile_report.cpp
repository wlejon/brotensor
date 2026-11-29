#include "profile_report.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <unordered_map>

namespace brotensor::detail::prof {

namespace {

// A gap shorter than this is launch latency: the GPU finished before the host
// issued the next op. Longer ones are host work, syncs and waits.
constexpr double kShortGapMs = 0.020;

struct Group {
    std::string name;
    std::uint64_t calls = 0;
    double ms = 0.0;
    double idle_before = 0.0;
    double work_ms = 0.0;   // time of the calls whose work is known
    double flops = 0.0;
    double bytes = 0.0;
    bool tc = false;
    double fill_ms = 0.0;   // sum of fill x ms over calls with a known fill
    double fill_w = 0.0;
    struct Shape {
        std::uint64_t calls = 0;
        double ms = 0.0;
        double flops = 0.0;
        double bytes = 0.0;
    };
    std::unordered_map<std::string, Shape> shapes;  // calls whose op named its shape
};

}  // namespace

void appendf(std::string& out, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) out.append(buf, static_cast<std::size_t>(std::min(n, static_cast<int>(sizeof(buf)) - 1)));
}

std::string render(const std::string& head, const std::string& host, std::vector<Activity> acts,
                   const Peaks& pk, int iterations) {
    const double it = iterations > 0 ? static_cast<double>(iterations) : 1.0;
    std::string out = head;
    if (acts.empty()) {
        out += "  no GPU work was recorded\n";
        return out;
    }
    std::sort(acts.begin(), acts.end(), [](const Activity& a, const Activity& b) { return a.start_ns < b.start_ns; });

    std::unordered_map<std::string, Group> groups;
    const double ns_ms = 1e-6;
    std::uint64_t cur_end = acts.front().start_ns, last = acts.front().end_ns;
    double idle_short = 0.0, idle_long = 0.0;
    std::uint64_t n_short = 0, n_long = 0;
    for (const Activity& a : acts) {
        Group& g = groups[a.name];
        if (g.name.empty()) g.name = a.name;
        if (a.start_ns > cur_end) {
            const double gap = static_cast<double>(a.start_ns - cur_end) * ns_ms;
            g.idle_before += gap;
            if (gap < kShortGapMs) { idle_short += gap; ++n_short; }
            else { idle_long += gap; ++n_long; }
        }
        cur_end = std::max(cur_end, a.end_ns);
        last = std::max(last, a.end_ns);

        const double ms = a.end_ns > a.start_ns ? static_cast<double>(a.end_ns - a.start_ns) * ns_ms : 0.0;
        ++g.calls;
        g.ms += ms;
        if (a.has_work) {
            g.work_ms += ms;
            g.flops += a.flops;
            g.bytes += a.bytes;
            g.tc = g.tc || a.tc;
            if (!a.shape.empty()) {
                Group::Shape& sh = g.shapes[a.shape];
                ++sh.calls;
                sh.ms += ms;
                sh.flops += a.flops;
                sh.bytes += a.bytes;
            }
        }
        if (a.fill >= 0.0) {
            g.fill_ms += a.fill * ms;
            g.fill_w += ms;
        }
    }
    const double span = static_cast<double>(last - acts.front().start_ns) * ns_ms;
    const double idle = idle_short + idle_long;
    const double busy = span - idle;

    appendf(out, "  GPU      span %.3f ms: busy %.3f ms (%.0f%%), idle %.3f ms: %.3f ms in %.0f gaps < %.0f us, "
                 "%.3f ms in %.0f longer\n",
            span / it, busy / it, span > 0 ? 100.0 * busy / span : 0.0, idle / it, idle_short / it,
            static_cast<double>(n_short) / it, kShortGapMs * 1e3, idle_long / it, static_cast<double>(n_long) / it);
    out += host;
    out += "\n";

    std::vector<const Group*> sorted;
    for (const auto& kv : groups) sorted.push_back(&kv.second);
    std::sort(sorted.begin(), sorted.end(), [](const Group* a, const Group* b) { return a->ms > b->ms; });

    appendf(out, "  %-44s %8s %8s %6s %9s %8s %5s %8s %5s %7s %5s\n", "op", "calls", "ms", "busy", "idle-pre",
            "avg-us", "fill", "TFLOP/s", "%pk", "GB/s", "%pk");
    constexpr std::size_t kRows = 30;
    Group rest;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        const Group& g = *sorted[i];
        if (i >= kRows) {
            rest.calls += g.calls;
            rest.ms += g.ms;
            rest.idle_before += g.idle_before;
            continue;
        }
        const std::string nm = g.name.size() > 44 ? g.name.substr(0, 41) + "..." : g.name;
        appendf(out, "  %-44s %8.1f %8.3f %5.1f%% %9.3f %8.1f", nm.c_str(), static_cast<double>(g.calls) / it,
                g.ms / it, busy > 0 ? 100.0 * g.ms / busy : 0.0, g.idle_before / it,
                g.calls ? g.ms / static_cast<double>(g.calls) * 1e3 : 0.0);
        if (g.fill_w > 0) appendf(out, " %4.0f%%", 100.0 * g.fill_ms / g.fill_w);
        else appendf(out, " %5s", "-");
        if (g.work_ms > 0 && g.flops > 0) {
            const double fl = g.flops / (g.work_ms * 1e-3);
            const double p = g.tc ? pk.tc : pk.fp32;
            if (p > 0) appendf(out, " %8.1f %4.0f%%", fl * 1e-12, 100.0 * fl / p);
            else appendf(out, " %8.1f %5s", fl * 1e-12, "-");
        } else {
            appendf(out, " %8s %5s", "-", "-");
        }
        if (g.work_ms > 0 && g.bytes > 0) {
            const double bw = g.bytes / (g.work_ms * 1e-3);
            if (pk.bw > 0) appendf(out, " %7.0f %4.0f%%", bw * 1e-9, 100.0 * bw / pk.bw);
            else appendf(out, " %7.0f %5s", bw * 1e-9, "-");
        } else {
            appendf(out, " %7s %5s", "-", "-");
        }
        out += "\n";
    }
    if (rest.calls) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "(%zu more ops)", sorted.size() - kRows);
        appendf(out, "  %-44s %8.1f %8.3f %5.1f%% %9.3f\n", nm, static_cast<double>(rest.calls) / it, rest.ms / it,
                busy > 0 ? 100.0 * rest.ms / busy : 0.0, rest.idle_before / it);
    }

    // The heaviest shapes of the ops that name them.
    constexpr std::size_t kShapeOps = 8, kShapesPerOp = 6;
    std::size_t shown = 0;
    for (const Group* gp : sorted) {
        if (shown == kShapeOps) break;
        if (gp->shapes.empty()) continue;
        if (shown++ == 0) out += "\n  by shape (heaviest ops that report one)\n";
        appendf(out, "  %s\n", gp->name.c_str());
        std::vector<std::pair<const std::string*, const Group::Shape*>> shs;
        for (const auto& kv : gp->shapes) shs.emplace_back(&kv.first, &kv.second);
        std::sort(shs.begin(), shs.end(), [](const auto& a, const auto& b) { return a.second->ms > b.second->ms; });
        for (std::size_t j = 0; j < shs.size() && j < kShapesPerOp; ++j) {
            const Group::Shape& sh = *shs[j].second;
            const double p = gp->tc ? pk.tc : pk.fp32;
            const double fl = sh.ms > 0 ? sh.flops / (sh.ms * 1e-3) : 0.0;
            const double bw = sh.ms > 0 ? sh.bytes / (sh.ms * 1e-3) : 0.0;
            appendf(out, "    %-40s %8.1f %8.3f %8.1f us %8.1f TFLOP/s %4.0f%% %7.0f GB/s %4.0f%%\n",
                    shs[j].first->c_str(), static_cast<double>(sh.calls) / it, sh.ms / it,
                    sh.ms / static_cast<double>(sh.calls) * 1e3, fl * 1e-12, p > 0 ? 100.0 * fl / p : 0.0,
                    bw * 1e-9, pk.bw > 0 ? 100.0 * bw / pk.bw : 0.0);
        }
        if (shs.size() > kShapesPerOp) appendf(out, "    (%zu more shapes)\n", shs.size() - kShapesPerOp);
    }

    out += "\n  busy: share of GPU busy time; idle-pre: GPU idle just before the op ran; fill: blocks over the\n"
           "  GPU's resident-block slots, per wave (100% fills every SM every wave); %pk: of the peak above\n"
           "  (tensor peak for ops on the tensor cores), for ops whose work is known; GB/s counts the bytes\n"
           "  the op must move, so past 100% they came from L2.\n";
    return out;
}

}  // namespace brotensor::detail::prof
