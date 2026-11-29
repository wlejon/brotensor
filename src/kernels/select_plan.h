#pragma once

// The launch plan of top_k_rows and of softmax over few long rows, shared by
// the GPU backends: each passes how it dispatches a MirKind::Topk kernel of
// a mode (src/kernels/mir_topk.cpp).
//
// top_k_rows: rows wider than 4 segments go in two passes: each 1024-column
// segment's k best (mode 4, k block-argmax rounds, for k <= kTopkSelectMaxK;
// else mode 3, every element ranked against the segment), then the k best of
// a row's nseg * k winners (mode 0) mapped back to columns (mode 2). Ties go
// to the lower column. Narrow rows are ranked whole (mode 0).
//
// softmax over fewer than 512 rows of 8192+ columns: each segment's (max,
// sum of exp) (mode 5), then every segment normalized against its row's fold
// of them (mode 6), a block per segment, where one block per row would leave
// the GPU idle.

#include "mir_topk.h"

#include <brotensor/tensor.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace brotensor::kernels {

// dispatch(mode, dtype, gx, gy, x, vals, idx, off, rows, cols, k, nseg)
using TopkDispatch =
    std::function<void(std::uint32_t, Dtype, std::uint32_t, std::uint32_t, const void*, void*, void*,
                       const void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t)>;

constexpr int kSelectSeg = 1024;
static_assert(kSelectSeg <= static_cast<int>(kTopkSelectSeg));

namespace select_detail {
inline char* at(const void* p, std::size_t off) {
    return const_cast<char*>(static_cast<const char*>(p)) + off;
}
}  // namespace select_detail

// Vals (R, k) FP32 and Idx (R, k) INT32 already sized.
inline void plan_top_k_rows(const Tensor& X, int k, Tensor& Vals, Tensor& Idx, const TopkDispatch& disp) {
    using select_detail::at;
    const int R = X.rows, C = X.cols;
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(X.dtype));
    const auto u = [](long long v) { return static_cast<std::uint32_t>(v); };
    if (C > 4 * kSelectSeg && k <= kSelectSeg) {
        const int nseg = (C + kSelectSeg - 1) / kSelectSeg;
        const bool select = k <= kTopkSelectMaxK;
        // Blocks of rows keep a launch's grid y within 65535.
        const int rows_per = std::max(1, 65535 / nseg);
        for (int r0 = 0; r0 < R; r0 += rows_per) {
            const int n = std::min(rows_per, R - r0);
            const char* x = at(X.data, static_cast<std::size_t>(r0) * C * es);
            char* vals = at(Vals.data, static_cast<std::size_t>(r0) * k * 4);
            char* idx = at(Idx.data, static_cast<std::size_t>(r0) * k * 4);
            Tensor v1 = Tensor::empty_on(X.device, n * nseg, k, Dtype::FP32);
            Tensor i1 = Tensor::empty_on(X.device, n * nseg, k, Dtype::INT32);
            disp(select ? 4u : 3u, X.dtype, select ? 1u : u(kSelectSeg / 256), u(n * nseg), x, v1.data, i1.data,
                 nullptr, u(kSelectSeg), u(C), u(k), u(nseg));
            Tensor pos = Tensor::empty_on(X.device, n, k, Dtype::INT32);
            const int c2 = nseg * k;
            disp(0u, Dtype::FP32, u((c2 + 255) / 256), u(n), v1.data, vals, pos.data, nullptr, u(n), u(c2), u(k), 0u);
            const long long total = static_cast<long long>(n) * k;
            disp(2u, Dtype::FP32, u((total + 255) / 256), 1u, i1.data, nullptr, idx, pos.data, u(n),
                 u(kSelectSeg), u(k), u(nseg));
        }
        return;
    }
    const std::uint64_t groups = (static_cast<std::uint64_t>(C) + 255) / 256;
    if (groups > 65535) throw std::runtime_error("brotensor: top_k_rows: rows longer than 16M elements");
    for (int r0 = 0; r0 < R; r0 += 65535) {
        const int n = std::min(65535, R - r0);
        disp(0u, X.dtype, u(groups), u(n), at(X.data, static_cast<std::size_t>(r0) * C * es),
             at(Vals.data, static_cast<std::size_t>(r0) * k * 4), at(Idx.data, static_cast<std::size_t>(r0) * k * 4),
             nullptr, u(n), u(C), u(k), 0u);
    }
}

// Runs the segmented softmax and returns true when the shape calls for it;
// false leaves it to the backend's one-block-per-row kernel. Y sized as X.
inline bool plan_softmax_long_rows(const Tensor& X, Tensor& Y, int rows, int cols, const TopkDispatch& disp) {
    const long long nseg = (cols + kSelectSeg - 1) / kSelectSeg;
    if (cols < 8 * kSelectSeg || rows >= 512 || rows * nseg > 65535) return false;
    const auto gy = static_cast<std::uint32_t>(rows * nseg);
    Tensor part = Tensor::empty_on(X.device, static_cast<int>(gy), 2, Dtype::FP32);
    disp(5u, X.dtype, 1u, gy, X.data, part.data, nullptr, nullptr, kSelectSeg, static_cast<std::uint32_t>(cols), 0u,
         static_cast<std::uint32_t>(nseg));
    disp(6u, X.dtype, 1u, gy, X.data, Y.data, part.data, nullptr, kSelectSeg, static_cast<std::uint32_t>(cols), 0u,
         static_cast<std::uint32_t>(nseg));
    return true;
}

}  // namespace brotensor::kernels
