// brotensor::profile_begin / profile_end on CUDA (profile.h).
//
// GPU times are CUPTI activity records: kernel, memcpy and memset start and
// end stamped by the GPU, so the profiler adds nothing to the streams and a
// host-bound region is measured as it runs. CUPTI is loaded at run time like
// the driver (BROTENSOR_CUPTI names the library, else the newest one under
// $CUDA_PATH/extras/CUPTI/lib64); only the few ABI pieces read here are
// declared, from cupti_activity.h (the leading fields of the kernel, memcpy and
// memset records have kept their offsets since CUDA 11).
//
// Each launch the driver wrappers issue during a session pushes an external
// correlation id (its slot in recs) around the driver call; CUPTI pairs that
// id with the call's correlation id, which the activity records carry, so a
// record finds the launch: its CUfunction (for occupancy), the host time of
// the call, and the work the op reported.

#include "cuda_profile.h"
#include "../profile_report.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace brotensor::detail::cuda::prof {

namespace rep = ::brotensor::detail::prof;
using rep::appendf;

std::atomic<bool> g_active{false};

namespace {

using Clock = std::chrono::steady_clock;

// ─── CUPTI ABI (cupti_activity.h) ──────────────────────────────────────────

using CUptiResult = int;
constexpr CUptiResult kCuptiSuccess = 0;
constexpr int kKindMemcpy = 1;
constexpr int kKindMemset = 2;
// External correlation records are emitted only beside driver API records,
// so kind DRIVER is on, and where CUPTI can select APIs every driver API but
// the ones the wrappers tag is switched off (cupti_driver_cbid.h:
// cuMemsetD8Async, cuMemcpyHtoD/HtoDAsync/DtoH/DtoHAsync/DtoDAsync_v2,
// cuMemcpy2DAsync_v2, cuLaunchKernel, cuGraphLaunch): tracing every call
// slowed a launch-bound model threefold. kDriverCbidLimit runs past the
// header's CBID_SIZE (784) for newer drivers; unknown ids are refused harmlessly.
constexpr int kKindDriver = 4;
constexpr std::uint32_t kTaggedApis[] = {216, 276, 277, 278, 279, 281, 289, 307, 514};
constexpr std::uint32_t kDriverCbidLimit = 1024;

bool is_tagged_api(std::uint32_t cbid) {
    for (std::uint32_t t : kTaggedApis) {
        if (t == cbid) return true;
    }
    return false;
}
constexpr int kKindConcurrentKernel = 10;
constexpr int kKindExternalCorrelation = 39;
constexpr int kExternalCustom0 = 3;
constexpr std::uint32_t kFlushForced = 1u;

using BufferRequested = void(BROTENSOR_CUDAAPI*)(std::uint8_t** buffer, std::size_t* size, std::size_t* max_records);
using BufferCompleted = void(BROTENSOR_CUDAAPI*)(CUcontext ctx, std::uint32_t stream, std::uint8_t* buffer,
                                                 std::size_t size, std::size_t valid);

struct Cupti {
    CUptiResult(BROTENSOR_CUDAAPI* register_callbacks)(BufferRequested, BufferCompleted) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* enable)(int kind) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* disable)(int kind) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* flush_all)(std::uint32_t flag) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* next_record)(std::uint8_t* buffer, std::size_t valid, void** record) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* push_external)(int kind, std::uint64_t id) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* pop_external)(int kind, std::uint64_t* id) = nullptr;
    CUptiResult(BROTENSOR_CUDAAPI* enable_driver_api)(std::uint32_t cbid, std::uint8_t enable) = nullptr;  // optional
    bool callbacks_registered = false;
    std::string path;
    bool ok() const {
        return register_callbacks && enable && disable && flush_all && next_record && push_external && pop_external;
    }
};

void* open_library(const std::string& path) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

template <typename Fn>
void resolve(void* lib, const char* name, Fn& out) {
#if defined(_WIN32)
    out = reinterpret_cast<Fn>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
    out = reinterpret_cast<Fn>(dlsym(lib, name));
#endif
}

// The CUPTI library to load: BROTENSOR_CUPTI, else the newest in the CUDA
// toolkit's CUPTI directory, else the plain name on the loader's path.
std::vector<std::string> cupti_candidates() {
    std::vector<std::string> out;
    if (const char* p = std::getenv("BROTENSOR_CUPTI"); p && *p) out.emplace_back(p);
    std::vector<std::filesystem::path> roots;
    if (const char* c = std::getenv("CUDA_PATH"); c && *c) roots.emplace_back(c);
#if !defined(_WIN32)
    if (const char* c = std::getenv("CUDA_HOME"); c && *c) roots.emplace_back(c);
    roots.emplace_back("/usr/local/cuda");
#endif
    for (const auto& root : roots) {
        std::error_code ec;
        const auto dir = root / "extras" / "CUPTI" / "lib64";
        std::vector<std::string> found;
        for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
            const std::string name = e.path().filename().string();
#if defined(_WIN32)
            if (name.rfind("cupti64_", 0) == 0 && e.path().extension() == ".dll") found.push_back(e.path().string());
#else
            if (name.rfind("libcupti.so", 0) == 0) found.push_back(e.path().string());
#endif
        }
        std::sort(found.rbegin(), found.rend());  // newest version first
        out.insert(out.end(), found.begin(), found.end());
    }
#if !defined(_WIN32)
    out.emplace_back("libcupti.so");
#endif
    return out;
}

Cupti& cupti() {
    static Cupti c;
    static std::once_flag once;
    std::call_once(once, [] {
        for (const std::string& path : cupti_candidates()) {
            void* lib = open_library(path);
            if (!lib) continue;
            resolve(lib, "cuptiActivityRegisterCallbacks", c.register_callbacks);
            resolve(lib, "cuptiActivityEnable", c.enable);
            resolve(lib, "cuptiActivityDisable", c.disable);
            resolve(lib, "cuptiActivityFlushAll", c.flush_all);
            resolve(lib, "cuptiActivityGetNextRecord", c.next_record);
            resolve(lib, "cuptiActivityPushExternalCorrelationId", c.push_external);
            resolve(lib, "cuptiActivityPopExternalCorrelationId", c.pop_external);
            resolve(lib, "cuptiActivityEnableDriverApi", c.enable_driver_api);
            if (c.ok()) {
                c.path = path;
                return;
            }
            c = Cupti{};
        }
    });
    return c;
}

// ─── Session state ─────────────────────────────────────────────────────────

struct Pending {
    double flops = 0.0;
    double bytes = 0.0;
    bool tc = false;
    bool set = false;
    char shape[40] = {};
};
thread_local Pending t_work;

// A kernel as launched: what occupancy and its work need.
struct KInfo {
    CUfunction fn = nullptr;
    std::uint32_t threads = 0;
    std::uint32_t smem = 0;
    double flops = 0.0;
    double bytes = 0.0;
    bool tc = false;
    bool has_work = false;
    std::string shape;
};
using KSeq = std::vector<KInfo>;

// The kernels this thread's capture has launched, in order.
thread_local std::shared_ptr<KSeq> t_seq;

// Each captured graph's kernels, under the graph and each exec made from it.
struct Graphs {
    std::mutex mu;
    std::unordered_map<const void*, std::shared_ptr<const KSeq>> seq;
};
Graphs& graphs() {
    static Graphs* g = new Graphs;  // outlives static destruction, as state() does
    return *g;
}

constexpr long long kCaptured = -2;  // begin(): the launch goes into a graph being captured

// One issuing call (kernel, graph, copy, memset).
struct Rec {
    KInfo k;
    std::shared_ptr<const KSeq> graph;  // a graph launch: the kernels it replays
    std::int64_t launch_ns = 0;
    std::int64_t total_ns = 0;
    Clock::time_point t_begin;
};

// The launch's KInfo, taking the work this thread reported for it.
KInfo take_info(const Launch& l) {
    KInfo k;
    k.fn = l.fn;
    k.threads = l.threads;
    k.smem = l.smem;
    if (l.fn && t_work.set) {
        k.flops = t_work.flops;
        k.bytes = t_work.bytes;
        k.tc = t_work.tc;
        k.has_work = true;
        k.shape = t_work.shape;
        t_work = Pending{};
    }
    return k;
}

// One GPU activity record.
struct Act {
    int kind = 0;
    std::uint64_t start = 0;
    std::uint64_t end = 0;
    std::uint32_t corr = 0;
    std::uint64_t blocks = 0;
    std::uint64_t bytes = 0;
    std::uint8_t copy_kind = 0;
    std::string name;
};

struct State {
    std::mutex mu;
    std::vector<Rec> recs;
    std::vector<Act> acts;
    std::unordered_map<std::uint32_t, std::uint64_t> ext;  // correlation id -> recs slot + 1
    Clock::time_point host_t0;
    // records CUPTI delivered without GPU stamps (a long run of graph
    // replays can outgrow its device-side record buffers)
    std::uint64_t unstamped = 0;
    std::uint64_t since_drain = 0;  // kernels, copies and sets issued since CUPTI was last drained
};

constexpr std::uint64_t kDrainEvery = 50000;

State& state() {
    static State* s = new State;  // outlives static destruction: CUPTI may still deliver buffers
    return *s;
}

template <typename T>
T field(const std::uint8_t* rec, std::size_t off) {
    T v;
    std::memcpy(&v, rec + off, sizeof(T));
    return v;
}

void BROTENSOR_CUDAAPI on_buffer_requested(std::uint8_t** buffer, std::size_t* size, std::size_t* max_records) {
    constexpr std::size_t kBytes = 8u << 20;
    *buffer = static_cast<std::uint8_t*>(std::malloc(kBytes));  // malloc: 16-byte aligned, CUPTI asks for 8
    *size = *buffer ? kBytes : 0;
    *max_records = 0;
}

void BROTENSOR_CUDAAPI on_buffer_completed(CUcontext, std::uint32_t, std::uint8_t* buffer, std::size_t,
                                           std::size_t valid) {
    Cupti& c = cupti();
    State& s = state();
    std::vector<Act> acts;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> ext;
    std::uint64_t unstamped = 0;
    auto keep = [&](Act&& a) {
        if (a.start == 0 || a.end < a.start) ++unstamped;
        else acts.push_back(std::move(a));
    };
    void* raw = nullptr;
    while (buffer && c.next_record(buffer, valid, &raw) == kCuptiSuccess) {
        const auto* r = static_cast<const std::uint8_t*>(raw);
        const int kind = field<int>(r, 0);
        if (kind == kKindConcurrentKernel) {
            Act a;
            a.kind = kKindConcurrentKernel;
            a.start = field<std::uint64_t>(r, 16);
            a.end = field<std::uint64_t>(r, 24);
            a.blocks = static_cast<std::uint64_t>(field<std::int32_t>(r, 52)) *
                       static_cast<std::uint64_t>(field<std::int32_t>(r, 56)) *
                       static_cast<std::uint64_t>(field<std::int32_t>(r, 60));
            a.corr = field<std::uint32_t>(r, 92);
            const char* nm = field<const char*>(r, 104);
            a.name = nm ? nm : "?";
            keep(std::move(a));
        } else if (kind == kKindMemcpy || kind == kKindMemset) {
            Act a;
            a.kind = kind;
            a.copy_kind = kind == kKindMemcpy ? field<std::uint8_t>(r, 4) : 0;
            a.bytes = field<std::uint64_t>(r, 8);
            a.start = field<std::uint64_t>(r, 16);
            a.end = field<std::uint64_t>(r, 24);
            a.corr = field<std::uint32_t>(r, 44);
            keep(std::move(a));
        } else if (kind == kKindExternalCorrelation) {
            ext.emplace_back(field<std::uint32_t>(r, 16), field<std::uint64_t>(r, 8));
        }
    }
    std::free(buffer);
    std::lock_guard<std::mutex> lk(s.mu);
    s.unstamped += unstamped;
    s.acts.insert(s.acts.end(), std::make_move_iterator(acts.begin()), std::make_move_iterator(acts.end()));
    for (const auto& [corr, id] : ext) s.ext[corr] = id;
}

// Dense mma.sync FP16/BF16 operands with FP32 accumulation, per SM per clock.
// GeForce parts (sm_75, 86, 89, 120) run FP32 accumulation at half the rate
// of their FP16 accumulation; the same chips sold as workstation or data-centre
// parts (T4, A10, L4, L40) run it at full rate, twice what this says.
double tc_flops_per_clk_sm(int major, int minor) {
    if (major == 8 && minor == 0) return 2048.0;
    if (major == 9 || major == 10) return 4096.0;
    if (major >= 7) return 512.0;
    return 0.0;
}

double fp32_flops_per_clk_sm(int major, int minor) {
    if (major == 8 && minor == 0) return 128.0;
    if (major <= 7) return 128.0;
    return 256.0;
}

const char* copy_name(std::uint8_t k) {
    switch (k) {
        case 1: return "memcpy HtoD";
        case 2: return "memcpy DtoH";
        case 8: return "memcpy DtoD";
        case 10: return "memcpy PtoP";
        default: return "memcpy";
    }
}

}  // namespace

void work(double flops, double bytes, bool tensor_cores, const char* shape) {
    if (!active()) return;
    t_work.flops = flops;
    t_work.bytes = bytes;
    t_work.tc = tensor_cores;
    t_work.set = true;
    if (shape) std::snprintf(t_work.shape, sizeof(t_work.shape), "%s", shape);
    else t_work.shape[0] = '\0';
}

void gemm_work(double batch, double m, double n, double k, double a_el, double b_el, double c_el,
               bool tensor_cores) {
    if (!active()) return;
    char shape[sizeof(Pending::shape)];
    if (batch > 1) std::snprintf(shape, sizeof(shape), "%.0fx %.0fx%.0fx%.0f", batch, m, n, k);
    else std::snprintf(shape, sizeof(shape), "%.0fx%.0fx%.0f", m, n, k);
    work(2.0 * batch * m * n * k, batch * (m * k * a_el + k * n * b_el + m * n * c_el), tensor_cores, shape);
}

void conv_work(double m, double cout, double k, double x_elems, double el, double partial_bytes,
               bool tensor_cores) {
    if (!active()) return;
    char shape[sizeof(Pending::shape)];
    std::snprintf(shape, sizeof(shape), "%.0fx%.0fx%.0f", m, cout, k);
    work(2.0 * m * cout * k, el * (x_elems + cout * k + m * cout) + partial_bytes, tensor_cores, shape);
}

thread_local int t_capture_depth = 0;

void capture_begin() {
    if (t_capture_depth++ == 0) t_seq = std::make_shared<KSeq>();
}

void capture_end(CUgraph graph, bool captured) {
    if (t_capture_depth == 0 || --t_capture_depth > 0) return;
    if (captured && graph && t_seq && !t_seq->empty()) {
        Graphs& g = graphs();
        std::lock_guard<std::mutex> lk(g.mu);
        g.seq[graph] = std::move(t_seq);
    }
    t_seq.reset();
}

void graph_instantiated(CUgraph graph, CUgraphExec exec) {
    Graphs& g = graphs();
    std::lock_guard<std::mutex> lk(g.mu);
    auto it = g.seq.find(graph);
    if (it != g.seq.end()) g.seq[exec] = it->second;
}

void graph_destroyed(const void* graph_or_exec) {
    Graphs& g = graphs();
    std::lock_guard<std::mutex> lk(g.mu);
    g.seq.erase(graph_or_exec);
}

long long begin() {
    if (t_capture_depth > 0) return kCaptured;
    Cupti& c = cupti();
    if (!c.ok()) return -1;
    State& s = state();
    long long slot;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.recs.emplace_back();
        s.recs.back().t_begin = Clock::now();
        slot = static_cast<long long>(s.recs.size() - 1);
    }
    c.push_external(kExternalCustom0, static_cast<std::uint64_t>(slot) + 1u);
    return slot;
}

void end(long long slot, const Launch& l, std::int64_t launch_ns) {
    if (slot == kCaptured) {
        if (l.fn && t_seq) t_seq->push_back(take_info(l));
        return;
    }
    if (slot < 0) return;
    std::uint64_t popped = 0;
    cupti().pop_external(kExternalCustom0, &popped);
    std::shared_ptr<const KSeq> graph;
    if (l.graph) {
        Graphs& g = graphs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.seq.find(l.graph);
        if (it != g.seq.end()) graph = it->second;
    }
    State& s = state();
    bool drain = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        Rec& r = s.recs[static_cast<std::size_t>(slot)];
        r.k = take_info(l);
        s.since_drain += graph ? graph->size() : 1u;
        r.graph = std::move(graph);
        r.launch_ns = launch_ns;
        r.total_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - r.t_begin).count();
        if (s.since_drain >= kDrainEvery) {
            s.since_drain = 0;
            drain = true;
        }
    }
    // CUPTI stamps a graph's kernels into a device buffer of about 100,000
    // records, sized when the context was made; replays past it fault. So
    // a long session waits for the GPU and drains the records now and then.
    if (drain) {
        drv::cuCtxSynchronize();
        cupti().flush_all(kFlushForced);
    }
}

void session_begin() {
    Cupti& c = cupti();
    State& s = state();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.recs.clear();
        s.acts.clear();
        s.ext.clear();
        s.since_drain = 0;
        s.host_t0 = Clock::now();
    }
    t_work = Pending{};
    if (c.ok()) {
        if (!c.callbacks_registered) {
            c.callbacks_registered = c.register_callbacks(on_buffer_requested, on_buffer_completed) == kCuptiSuccess;
        }
        // Work issued before the session is drained first, so it is not counted.
        drv::cuCtxSynchronize();
        c.flush_all(kFlushForced);
        {
            std::lock_guard<std::mutex> lk(s.mu);
            s.acts.clear();
            s.ext.clear();
            s.unstamped = 0;
        }
        for (int k : {kKindConcurrentKernel, kKindMemcpy, kKindMemset, kKindExternalCorrelation}) c.enable(k);
        c.enable(kKindDriver);
        if (c.enable_driver_api) {
            for (std::uint32_t cbid = 1; cbid < kDriverCbidLimit; ++cbid) {
                if (!is_tagged_api(cbid)) c.enable_driver_api(cbid, 0);
            }
        }
        s.host_t0 = Clock::now();
    }
    g_active.store(true, std::memory_order_relaxed);
}

std::string session_end(int iterations) {
    g_active.store(false, std::memory_order_relaxed);
    State& s = state();
    const double host_span_ms = std::chrono::duration<double, std::milli>(Clock::now() - s.host_t0).count();
    drv::cuCtxSynchronize();
    Cupti& c = cupti();
    const double it = iterations > 0 ? static_cast<double>(iterations) : 1.0;
    if (!c.ok()) {
        return "  CUDA: CUPTI not found (set BROTENSOR_CUPTI to the cupti library, or CUDA_PATH to a CUDA "
               "toolkit)\n";
    }
    c.flush_all(kFlushForced);
    for (int k : {kKindConcurrentKernel, kKindMemcpy, kKindMemset, kKindExternalCorrelation}) c.disable(k);
    c.disable(kKindDriver);
    if (c.enable_driver_api) {
        for (std::uint32_t cbid = 1; cbid < kDriverCbidLimit; ++cbid) {
            if (!is_tagged_api(cbid)) c.enable_driver_api(cbid, 1);
        }
    }
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.acts.empty()) return {};

    // Device and its peaks.
    const int dev = current_device();
    const int sms = device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    const int major = device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    const int minor = device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    const double clk_hz = device_attribute(dev, CU_DEVICE_ATTRIBUTE_CLOCK_RATE) * 1e3;
    const double mem_hz = device_attribute(dev, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE) * 1e3;
    const double bus_bytes = device_attribute(dev, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH) / 8.0;
    const double peak_fp32 = sms * clk_hz * fp32_flops_per_clk_sm(major, minor);
    const double peak_tc = sms * clk_hz * tc_flops_per_clk_sm(major, minor);
    const double peak_bw = 2.0 * mem_hz * bus_bytes;
    char dev_name[128] = "?";
    CUdevice cu_dev = 0;
    if (drv::cuDeviceGet(&cu_dev, dev) == CUDA_SUCCESS) drv::cuDeviceGetName(dev_name, sizeof(dev_name), cu_dev);
    std::string head;
    appendf(head, "  device   CUDA %s: %d SMs @ %.2f GHz, sm_%d%d\n", dev_name, sms, clk_hz * 1e-9, major, minor);
    appendf(head, "  peaks    FP32 %.1f TFLOP/s, tensor FP16/BF16 -> FP32 %.1f TFLOP/s, DRAM %.0f GB/s\n",
            peak_fp32 * 1e-12, peak_tc * 1e-12, peak_bw * 1e-9);
    if (s.unstamped > 0)
        appendf(head, "  lost     %llu records came back without GPU times and are left out: profile fewer "
                      "graph replays\n",
                static_cast<unsigned long long>(s.unstamped));

    std::vector<Act>& acts = s.acts;
    std::sort(acts.begin(), acts.end(), [](const Act& a, const Act& b) { return a.start < b.start; });
    auto rec_of = [&](const Act& a) -> const Rec* {
        auto e = s.ext.find(a.corr);
        if (e == s.ext.end() || e->second == 0 || e->second > s.recs.size()) return nullptr;
        return &s.recs[static_cast<std::size_t>(e->second - 1)];
    };

    std::map<std::tuple<CUfunction, std::uint32_t, std::uint32_t>, int> occ;

    // Each kernel record's KInfo: a kernel launch's own, or for a graph
    // launch the captured kernel at the record's place in start order (when
    // the replay ran as many kernels as were captured).
    std::vector<const KInfo*> info(acts.size(), nullptr);
    {
        std::unordered_map<const Rec*, std::vector<std::size_t>> rec_acts;
        for (std::size_t i = 0; i < acts.size(); ++i) {
            if (acts[i].kind != kKindConcurrentKernel) continue;
            if (const Rec* r = rec_of(acts[i])) rec_acts[r].push_back(i);
        }
        for (const auto& [r, idx] : rec_acts) {
            if (r->graph) {
                if (idx.size() != r->graph->size()) continue;
                for (std::size_t j = 0; j < idx.size(); ++j) info[idx[j]] = &(*r->graph)[j];
            } else if (idx.size() == 1) {
                info[idx[0]] = &r->k;
            }
        }
    }

    std::vector<rep::Activity> out_acts;
    out_acts.reserve(acts.size());
    for (std::size_t ai = 0; ai < acts.size(); ++ai) {
        const Act& a = acts[ai];
        rep::Activity& g = out_acts.emplace_back();
        g.name = a.kind == kKindConcurrentKernel ? a.name
                 : a.kind == kKindMemset         ? std::string("memset")
                                                 : std::string(copy_name(a.copy_kind));
        g.start_ns = a.start;
        g.end_ns = a.end;
        if (a.kind == kKindConcurrentKernel) {
            const KInfo* k = info[ai];
            if (k && k->has_work) {
                g.has_work = true;
                g.flops = k->flops;
                g.bytes = k->bytes;
                g.tc = k->tc;
                g.shape = k->shape;
            }
            if (k && k->fn && sms > 0 && a.blocks > 0) {
                auto key = std::make_tuple(k->fn, k->threads, k->smem);
                auto o = occ.find(key);
                if (o == occ.end()) {
                    int n = 0;
                    if (drv::cuOccupancyMaxActiveBlocksPerMultiprocessor(&n, k->fn, static_cast<int>(k->threads),
                                                                        k->smem) != CUDA_SUCCESS) n = 0;
                    o = occ.emplace(key, n).first;
                }
                if (o->second > 0) {
                    const double waves = static_cast<double>(a.blocks) / (static_cast<double>(o->second) * sms);
                    g.fill = waves / std::ceil(waves);
                }
            }
        } else if (a.kind == kKindMemset || a.copy_kind == 8) {
            // Device-side traffic: a memset writes its bytes, a DtoD copy reads and writes them.
            g.has_work = true;
            g.bytes = static_cast<double>(a.bytes) * (a.kind == kKindMemset ? 1.0 : 2.0);
        }
    }

    std::uint64_t launches = 0, graph_launches = 0;
    double launch_ns = 0.0, prof_ns = 0.0;
    for (const Rec& r : s.recs) {
        if (r.graph) ++graph_launches;
        if (!r.k.fn) continue;
        ++launches;
        launch_ns += static_cast<double>(r.launch_ns);
        prof_ns += static_cast<double>(r.total_ns - r.launch_ns);
    }

    std::string host;
    appendf(host, "  host     submit span %.3f ms; %.0f kernel launches, %.1f us each in the driver "
                  "(+%.1f us tagging them); %.0f graph launches\n",
            host_span_ms / it, static_cast<double>(launches) / it, launches ? launch_ns / launches * 1e-3 : 0.0,
            launches ? prof_ns / launches * 1e-3 : 0.0, static_cast<double>(graph_launches) / it);
    return rep::render(head, host, std::move(out_acts), rep::Peaks{peak_fp32, peak_tc, peak_bw}, iterations);
}

}  // namespace brotensor::detail::cuda::prof
