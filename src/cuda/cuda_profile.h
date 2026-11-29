#pragma once

// The CUDA side of brotensor::profile_begin / profile_end (profile.h). GPU
// times come from CUPTI's activity records (loaded at run time, as the driver
// is); the driver wrappers (cuda_driver.cpp) tag each kernel, graph, copy and
// memset they issue with an external correlation id, so a record finds the
// launch that issued it and the work the op reported for it. A graph's
// kernels are recorded as it is captured, in order, and handed to the kernel
// records of each replay in the order they start.

#include "cuda_driver.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace brotensor::detail::cuda::prof {

extern std::atomic<bool> g_active;
extern thread_local int t_capture_depth;
// Work is recorded during a session, and while this thread captures a graph
// (whose kernels may replay inside a later session).
inline bool active() { return g_active.load(std::memory_order_relaxed) || t_capture_depth > 0; }

// The work of the next kernel this thread launches: floating-point operations
// (on the tensor cores or the FP32 pipes) and the bytes it must move to or
// from DRAM at least. Ignored unless active().
void work(double flops, double bytes, bool tensor_cores);

// work() for `batch` (m, k) x (k, n) products whose operands and C (elements
// of a_el, b_el, c_el bytes) each cross DRAM once.
inline void gemm_work(double batch, double m, double n, double k, double a_el, double b_el, double c_el,
                      bool tensor_cores) {
    if (active()) work(2.0 * batch * m * n * k, batch * (m * k * a_el + k * n * b_el + m * n * c_el), tensor_cores);
}

// work() for an implicit-GEMM conv: M output pixels x Cout channels over a K
// = Cin*kH*kW reduction, reading x_elems input elements and the Cout x K
// weights and writing Y (all of el bytes), plus split-K partials it writes.
inline void conv_work(double m, double cout, double k, double x_elems, double el, double partial_bytes,
                      bool tensor_cores) {
    if (active()) work(2.0 * m * cout * k, el * (x_elems + cout * k + m * cout) + partial_bytes, tensor_cores);
}

// work() for a split-K fold: adds the splits - 1 FP32 partials of n_out
// outputs into Y (y_el bytes an element, read and written).
inline void fold_work(double n_out, double splits, double y_el) {
    if (active()) work(n_out * (splits - 1), n_out * (4.0 * (splits - 1) + 2.0 * y_el), false);
}

// What the driver wrappers report.
struct Launch {
    CUfunction fn = nullptr;      // kernels (for occupancy)
    std::uint32_t threads = 0;
    std::uint32_t smem = 0;
    CUgraphExec graph = nullptr;  // graph launches
};
// begin() before issuing, end() after, on the issuing thread, while active().
long long begin();
void end(long long slot, const Launch& l, std::int64_t launch_ns);

// Stream capture on this thread (around cuStreamBeginCapture / EndCapture),
// and the graph's life: the kernels captured go with the graph to its execs.
void capture_begin();
void capture_end(CUgraph graph, bool captured);
void graph_instantiated(CUgraph graph, CUgraphExec exec);
void graph_destroyed(const void* graph_or_exec);

void session_begin();
std::string session_end(int iterations);

}  // namespace brotensor::detail::cuda::prof
