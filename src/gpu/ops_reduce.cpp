// Row and column reductions and per-row selection on every GPU backend:
// sum_rows, sum_cols, argmax_rows, top_k_rows, segment_softmax_stats.
// Sums are written in X's dtype with FP32 accumulation; argmax writes INT32
// when Idx is INT32-typed, FP32 otherwise, ties keep the lowest index; top-k
// values are FP32 and indices INT32. Kernels: src/kernels/mir_reduce.cpp and
// the Topk kernel planned by kernels::plan_top_k_rows.

#include "common.h"
#include "ops.h"
#include "select.h"

#include <algorithm>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

void reduce(const char* op, MirKind kind, std::uint32_t op_mode, const Tensor& X, Tensor& Y, Dtype out_dt,
            std::uint32_t gx, int lanes, std::uint8_t flags, std::uint32_t m, std::uint32_t n) {
    Launch l = launch_1d(op, X.device, {kind, op_mode, X.dtype, out_dt, lanes8(lanes), Dtype::FP32, flags}, gx,
                         static_cast<double>(m) * n * dtype_size_bytes(X.dtype));
    launch(l, {X.data, Y.data, m, n});
}

void reduce_rows_op(const char* op, std::uint32_t op_mode, const Tensor& X, Tensor& Y) {
    require_fp(X.dtype, op);
    ensure(Y, X.rows, 1, X.dtype);
    if (X.rows == 0) return;
    if (X.cols == 0) { Y.zero(); return; }
    const std::uint32_t m = u32(X.rows, op), n = u32(X.cols, op);
    reduce(op, MirKind::SumRows, op_mode, X, Y, X.dtype, std::min(m, 65535u),
           kernels::vec_lanes(X.dtype, n, addr(X)), 0, m, n);
}

void sum_rows(const Tensor& X, Tensor& Y)  { reduce_rows_op("sum_rows", 0u, X, Y); }
void mean_rows(const Tensor& X, Tensor& Y) { reduce_rows_op("mean_rows", 1u, X, Y); }
void max_rows(const Tensor& X, Tensor& Y)  { reduce_rows_op("max_rows", 2u, X, Y); }
void min_rows(const Tensor& X, Tensor& Y)  { reduce_rows_op("min_rows", 3u, X, Y); }

void reduce_cols_op(const char* op, std::uint32_t op_mode, const Tensor& X, Tensor& Y) {
    require_fp(X.dtype, op);
    ensure(Y, 1, X.cols, X.dtype);
    if (X.cols == 0) return;
    if (X.rows == 0) { Y.zero(); return; }
    const std::uint32_t m = u32(X.rows, op), n = u32(X.cols, op);
    const int lanes = kernels::vec_lanes(X.dtype, n, addr(X), addr(Y));
    reduce(op, MirKind::SumCols, op_mode, X, Y, X.dtype, kernels::groups_1d(n, lanes), lanes, 0, m, n);
}

void sum_cols(const Tensor& X, Tensor& Y)  { reduce_cols_op("sum_cols", 0u, X, Y); }
void mean_cols(const Tensor& X, Tensor& Y) { reduce_cols_op("mean_cols", 1u, X, Y); }

void argmax_rows(const Tensor& X, Tensor& Idx) {
    constexpr const char* op = "argmax_rows";
    require_fp(X.dtype, op);
    const Dtype out_dt = (Idx.dtype == Dtype::INT32) ? Dtype::INT32 : Dtype::FP32;
    ensure(Idx, X.rows, 1, out_dt);
    if (X.rows == 0) return;
    if (X.cols == 0) { Idx.zero(); return; }
    const std::uint32_t m = u32(X.rows, op), n = u32(X.cols, op);
    reduce(op, MirKind::ArgmaxRows, 0u, X, Idx, out_dt, std::min(m, 65535u),
           kernels::vec_lanes(X.dtype, n, addr(X)), out_dt == Dtype::INT32 ? 1u : 0u, m, n);
}

void top_k_rows(const Tensor& X, int k, Tensor& Vals, Tensor& Idx) {
    constexpr const char* op = "top_k_rows";
    require_fp(X.dtype, op);
    if (k < 1) fail(op, "k must be >= 1");
    if (k > X.cols) fail(op, "k must be <= C (per-row length)");
    ensure(Vals, X.rows, k, Dtype::FP32);
    ensure(Idx, X.rows, k, Dtype::INT32);
    if (X.rows == 0) return;
    kernels::plan_top_k_rows(X, k, Vals, Idx, topk_dispatch(X.device));
}

// Offsets are device data: the kernel clamps them to the logits (the CPU
// reference throws on a bad table instead). Stats are in the logits' dtype.
void segment_softmax_stats(const Tensor& logits, const Tensor& seg_offsets, Tensor& out) {
    constexpr const char* op = "segment_softmax_stats";
    require_fp(logits.dtype, op);
    if (seg_offsets.dtype != Dtype::INT32 || seg_offsets.rows < 1) fail(op, "seg_offsets must be (S+1, 1) INT32");
    const int S = seg_offsets.rows - 1;
    ensure(out, S, 4, logits.dtype);
    if (S == 0) return;
    const std::uint32_t total = u32(logits.size(), op);
    Launch l = launch_1d(op, logits.device, {MirKind::Topk, 1u, logits.dtype},
                         static_cast<std::uint32_t>(std::min(S, 65535)));
    launch(l, {logits.data, out.data, nullptr, seg_offsets.data, 0u, total, 0u, static_cast<std::uint32_t>(S)});
}

}  // namespace

kernels::TopkDispatch topk_dispatch(Device dev) {
    return [dev](std::uint32_t mode, Dtype dt, std::uint32_t gx, std::uint32_t gy, const void* x, void* vals,
                 void* idx, const void* off, std::uint32_t rows, std::uint32_t cols, std::uint32_t k,
                 std::uint32_t nseg) {
        Launch l;
        l.op = "top_k";
        l.dev = dev;
        l.key = {MirKind::Topk, mode, dt};
        l.grid = {gx, gy, 1};
        launch(l, {x, vals, idx, off, rows, cols, k, nseg});
    };
}

void fill_vtable_reduce(detail::OpsVTable& v) {
    fill(v.sum_rows, &sum_rows);
    fill(v.sum_cols, &sum_cols);
    fill(v.mean_rows, &mean_rows);
    fill(v.mean_cols, &mean_cols);
    fill(v.max_rows, &max_rows);
    fill(v.min_rows, &min_rows);
    fill(v.argmax_rows, &argmax_rows);
    fill(v.top_k_rows, &top_k_rows);
    fill(v.segment_softmax_stats, &segment_softmax_stats);
}

}  // namespace brotensor::gpu
