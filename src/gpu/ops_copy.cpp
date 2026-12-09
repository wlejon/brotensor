// Data movement on every GPU backend: contiguous and strided copies, row,
// batched-row and NCHW-channel concats and splits, and the NCHW <-> sequence
// transposes. Offsets and pitches are in elements of the source dtype; outputs
// are resized to the input's dtype. Contiguous copies go through the
// backend's device copy (recorded on the stream); strided copies run
// MirKind::Copy2d and transposes MirKind::Transpose, both grid-striding.

#include "common.h"
#include "ops.h"

#include <algorithm>
#include <vector>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

std::size_t elem_bytes(Dtype dt, const char* op) {
    const int e = dtype_size_bytes(dt);
    if (e <= 0) fail(op, "not defined for block-quantised dtypes");
    return static_cast<std::size_t>(e);
}

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

void ensure_ll(Tensor& t, long long r, long long c, Dtype dt, const char* op) {
    if (r < 0 || c < 0 || r > 0x7fffffffLL || c > 0x7fffffffLL) fail(op, "output too large");
    ensure(t, static_cast<int>(r), static_cast<int>(c), dt);
}

const char* at(const void* p, std::size_t bytes) { return static_cast<const char*>(p) + bytes; }
char* at(void* p, std::size_t bytes) { return static_cast<char*>(p) + bytes; }

// out[b][c][r] = in[b][r][c] for in of shape (batch, rows, cols).
void transpose(const char* op, const Tensor& X, Tensor& Y, int batch, int rows, int cols) {
    const std::size_t es = elem_bytes(X.dtype, op);
    if (es != 2 && es != 4) fail(op, "FP32 / FP16 / BF16 only");
    if (batch == 0 || rows == 0 || cols == 0) return;
    if (static_cast<long long>(batch) * rows * cols > X.size()) fail(op, "X is smaller than N*C*H*W");
    const std::uint32_t ub = static_cast<std::uint32_t>(batch), ur = static_cast<std::uint32_t>(rows),
                        uc = static_cast<std::uint32_t>(cols);
    Launch l = launch_1d(op, X.device, {MirKind::Transpose, static_cast<std::uint32_t>(es)},
                         std::min<std::uint32_t>((uc + 31) / 32, 65535));
    l.grid.y = std::min<std::uint32_t>((ur + 31) / 32, 65535);
    l.grid.z = std::min<std::uint32_t>(ub, 65535);
    launch(l, {X.data, Y.data, ub, ur, uc});
}

}  // namespace

void copy_d2d(const Tensor& src, int src_off, Tensor& dst, int dst_off, int n) {
    if (n <= 0) return;
    const std::size_t e = elem_bytes(src.dtype, "copy_d2d");
    copy_bytes(src.device, at(dst.data, e * static_cast<std::size_t>(dst_off)),
               at(src.data, e * static_cast<std::size_t>(src_off)), e * static_cast<std::size_t>(n));
}

void copy_d2d_strided(const Tensor& src, int src_off, int src_pitch, Tensor& dst, int dst_off, int dst_pitch,
                      int width, int height) {
    constexpr const char* op = "copy_d2d_strided";
    if (width <= 0 || height <= 0) return;
    const std::size_t e = elem_bytes(src.dtype, op);
    copy_2d(op, src.device, at(dst.data, e * static_cast<std::size_t>(dst_off)), dst_pitch,
            at(src.data, e * static_cast<std::size_t>(src_off)), src_pitch, width, height, e);
}

void copy_2d(const char* op, Device dev, void* d0, int dst_pitch, const void* s0, int src_pitch, int width,
             int height, std::size_t e) {
    if (width <= 0 || height <= 0) return;
    if ((src_pitch == width && dst_pitch == width) || height == 1) {
        copy_bytes(dev, d0, s0, e * static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
        return;
    }
    std::uint32_t mult = 1;
    if (e == 8) { mult = 2; e = 4; }  // 8-byte elements move as pairs of 32-bit words
    const std::uint32_t sp = static_cast<std::uint32_t>(src_pitch) * mult;
    const std::uint32_t dp = static_cast<std::uint32_t>(dst_pitch) * mult;
    const std::uint32_t w = static_cast<std::uint32_t>(width) * mult;
    const std::uint32_t h = static_cast<std::uint32_t>(height);
    const int lanes = kernels::copy2d_lanes(static_cast<int>(e), w, sp, dp, addr(s0), addr(d0));
    const std::uint32_t nv = w / static_cast<std::uint32_t>(lanes);
    Launch l = launch_1d(op, dev,
                         {MirKind::Copy2d, static_cast<std::uint32_t>(e), Dtype::FP32, Dtype::FP32, lanes8(lanes)},
                         std::max<std::uint32_t>(1u, std::min<std::uint32_t>((nv + 255u) / 256u, 64u)),
                         2.0 * static_cast<double>(e) * w * h);
    l.grid.y = std::min<std::uint32_t>(h, 65535u);
    launch(l, {s0, d0, sp, dp, w, h});
}

namespace {

void concat_rows(const std::vector<const Tensor*>& parts, Tensor& out) {
    constexpr const char* op = "concat_rows";
    long long total = 0;
    Dtype dt = Dtype::FP32;
    bool seen = false;
    for (const Tensor* p : parts) {
        if (!p) continue;
        total += p->size();
        if (!seen) { dt = p->dtype; seen = true; }
    }
    ensure_ll(out, total, 1, dt, op);
    if (total == 0) return;
    const std::size_t e = elem_bytes(dt, op);
    std::size_t off = 0;
    for (const Tensor* p : parts) {
        if (!p || p->size() == 0) continue;
        need(op, p->dtype == dt, "parts differ in dtype");
        const std::size_t bytes = e * static_cast<std::size_t>(p->size());
        copy_bytes(out.device, at(out.data, off), p->data, bytes);
        off += bytes;
    }
}

void split_rows(const Tensor& in, const std::vector<Tensor*>& parts) {
    const std::size_t e = elem_bytes(in.dtype, "split_rows");
    std::size_t off = 0;
    for (Tensor* p : parts) {
        if (!p || p->size() == 0) continue;
        const std::size_t bytes = e * static_cast<std::size_t>(p->size());
        copy_bytes(in.device, p->data, at(in.data, off), bytes);
        off += bytes;
    }
}

// out (B, sum of widths) = the parts side by side, row by row (null parts
// skipped), in the first part's dtype.
void concat_batched_rows(const std::vector<const Tensor*>& parts, Tensor& out) {
    constexpr const char* op = "concat_batched_rows";
    int B = -1;
    long long total = 0;
    Dtype dt = Dtype::FP32;
    for (const Tensor* p : parts) {
        if (!p) continue;
        if (B < 0) { B = p->rows; dt = p->dtype; }
        need(op, p->rows == B, "parts must have the same number of rows");
        need(op, p->dtype == dt, "parts must share a dtype");
        total += p->cols;
    }
    if (B < 0) {
        ensure(out, 0, 0, Dtype::FP32);
        return;
    }
    ensure_ll(out, B, total, dt, op);
    long long off = 0;
    for (const Tensor* p : parts) {
        if (!p || p->cols == 0) continue;
        if (B > 0) {
            copy_d2d_strided(*p, 0, p->cols, out, static_cast<int>(off), static_cast<int>(total), p->cols, B);
        }
        off += p->cols;
    }
}

void concat_nchw_channels(const std::vector<const Tensor*>& parts, int N, int H, int W,
                          const std::vector<int>& C_per_part, Tensor& out) {
    constexpr const char* op = "concat_nchw_channels";
    need(op, parts.size() == C_per_part.size(), "parts.size() != C_per_part.size()");
    need(op, !parts.empty() && parts[0], "no parts");
    const Dtype dt = parts[0]->dtype;
    long long total_C = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        need(op, parts[i] != nullptr, "null part");
        need(op, parts[i]->dtype == dt, "parts must share a dtype");
        need(op, parts[i]->size() == static_cast<long long>(N) * C_per_part[i] * H * W,
             "part size mismatch (expected N*C_i*H*W)");
        total_C += C_per_part[i];
    }
    const long long HW = static_cast<long long>(H) * W;
    ensure_ll(out, N, total_C * HW, dt, op);
    long long c_off = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const long long chunk = C_per_part[i] * HW;
        if (chunk > 0 && N > 0) {
            copy_d2d_strided(*parts[i], 0, static_cast<int>(chunk), out, static_cast<int>(c_off * HW),
                             static_cast<int>(total_C * HW), static_cast<int>(chunk), N);
        }
        c_off += C_per_part[i];
    }
}

void concat_nchw_channels_backward(const Tensor& dY, int N, int H, int W, const std::vector<int>& C_per_part,
                                   const std::vector<Tensor*>& parts) {
    constexpr const char* op = "concat_nchw_channels_backward";
    need(op, parts.size() == C_per_part.size(), "parts.size() != C_per_part.size()");
    long long total_C = 0;
    for (int c : C_per_part) total_C += c;
    const long long HW = static_cast<long long>(H) * W;
    need(op, dY.size() == N * total_C * HW, "dY size mismatch");
    long long c_off = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        need(op, parts[i] != nullptr, "null part");
        const long long chunk = C_per_part[i] * HW;
        ensure_ll(*parts[i], N, chunk, dY.dtype, op);
        if (chunk > 0 && N > 0) {
            copy_d2d_strided(dY, static_cast<int>(c_off * HW), static_cast<int>(total_C * HW), *parts[i], 0,
                             static_cast<int>(chunk), static_cast<int>(chunk), N);
        }
        c_off += C_per_part[i];
    }
}

void nchw_to_sequence(const Tensor& X, int N, int C, int H, int W, Tensor& Y) {
    constexpr const char* op = "nchw_to_sequence";
    need(op, N >= 0 && C >= 0 && H >= 0 && W >= 0, "negative dimension");
    const long long HW = static_cast<long long>(H) * W;
    ensure_ll(Y, N * HW, C, X.dtype, op);
    transpose(op, X, Y, N, C, static_cast<int>(HW));  // (C, HW) -> (HW, C) per image
}

void sequence_to_nchw(const Tensor& X, int N, int C, int H, int W, Tensor& Y) {
    constexpr const char* op = "sequence_to_nchw";
    need(op, N >= 0 && C >= 0 && H >= 0 && W >= 0, "negative dimension");
    const long long HW = static_cast<long long>(H) * W;
    ensure_ll(Y, N, C * HW, X.dtype, op);
    transpose(op, X, Y, N, static_cast<int>(HW), C);  // (HW, C) -> (C, HW) per image
}

}  // namespace

void fill_vtable_copy(detail::OpsVTable& v) {
    fill(v.copy_d2d, &copy_d2d);
    fill(v.copy_d2d_strided, &copy_d2d_strided);
    fill(v.concat_rows, &concat_rows);
    fill(v.split_rows, &split_rows);
    fill(v.concat_batched_rows, &concat_batched_rows);
    fill(v.concat_nchw_channels, &concat_nchw_channels);
    fill(v.concat_nchw_channels_backward, &concat_nchw_channels_backward);
    fill(v.nchw_to_sequence, &nchw_to_sequence);
    fill(v.sequence_to_nchw, &sequence_to_nchw);
}

}  // namespace brotensor::gpu
