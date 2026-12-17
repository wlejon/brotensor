// NCHW spatial ops on every GPU backend: the 2x resamples and their two
// gather backwards, arbitrary-scale interpolation (nearest / bilinear /
// bicubic, half-pixel or corner-aligned), adaptive average and max pooling,
// the convex upsample (MirKind::Resample), and the pure gathers
// (MirKind::Remap): padding, crop and its backward, unfold, window partition /
// reverse, pixel (un)shuffles, DiT unpatchify, row gather / scatter. FP32 /
// FP16 / BF16 storage (FP32 arithmetic for the resamples, bit-exact copies for
// the gathers), outputs resized to the op's shape in the input's dtype and
// overwritten. The backwards (MirKind::ResampleBwd) gather per input pixel,
// without atomics, except max pooling's walk.

#include "common.h"
#include "ops.h"

#include <algorithm>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

constexpr std::uint32_t kCpt = 16;  // channels per invocation (Resample / Remap CPT)

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }
std::int32_t i32(int v) { return static_cast<std::int32_t>(v); }

void ensure_out(Tensor& t, long long r, long long c, Dtype dt, const char* op) {
    if (r < 0 || c < 0 || c > 0x7fffffffLL || r > 0x7fffffffLL) fail(op, "output too large");
    if (t.rows != r || t.cols != c || t.dtype != dt) t.resize(static_cast<int>(r), static_cast<int>(c), dt);
}

// One workgroup per 256 output pixels x kCpt channels x one image.
bool plane_grid(std::uint64_t plane, std::uint64_t channels, std::uint64_t images, Grid& g, const char* op) {
    if (plane == 0 || channels == 0 || images == 0) return false;
    const std::uint64_t gy = cdiv(channels, kCpt);
    if (gy > 65535 || images > 65535) fail(op, "too many channels or images for one dispatch");
    g.x = static_cast<std::uint32_t>(std::min<std::uint64_t>(cdiv(plane, 256), 65535));
    g.y = static_cast<std::uint32_t>(gy);
    g.z = static_cast<std::uint32_t>(images);
    return true;
}

Launch grid_launch(const char* op, Device dev, const MirKey& key, const Grid& g) {
    Launch l = launch_1d(op, dev, key, g.x);
    l.grid = g;
    return l;
}

MirKey resample_key(Dtype dt, std::uint32_t mode, std::uint32_t align, std::uint32_t imode, const char* op) {
    require_fp(dt, op);
    const std::uint8_t flags = static_cast<std::uint8_t>(((imode & 3u) << 1) | (align & 1u));
    return MirKey{MirKind::Resample, mode, dt, dt, 1, Dtype::FP32, flags};
}

MirKey remap_key(Dtype dt, std::uint32_t mode, const char* op) {
    const int es = dtype_size_bytes(dt);
    if (es != 2 && es != 4) fail(op, "FP32 / FP16 / BF16 / INT32 only");
    return MirKey{MirKind::Remap, mode, Dtype::FP32, Dtype::FP32, static_cast<std::uint8_t>(es)};
}

void check_nchw(const char* op, const Tensor& X, int N, int C, int H, int W) {
    need(op, N >= 0 && C >= 0 && H >= 0 && W >= 0, "negative dimension");
    need(op, X.size() >= static_cast<long long>(N) * C * H * W, "X is smaller than N*C*H*W");
}

// Resample kernel: X (N, C, hi, wi) -> Y (N, C, ho, wo); aux and the window
// arguments only for max pooling and the convex upsample.
void resample_launch(const char* op, const Tensor& X, std::uint32_t mode, std::uint32_t align, std::uint32_t imode,
                     int N, int C, int hi, int wi, int ho, int wo, const void* aux, Tensor& Y,
                     std::initializer_list<std::int32_t> win = {0, 0, 0, 0, 0, 0}) {
    Grid g;
    if (!plane_grid(std::uint64_t(ho) * wo, C, N, g, op)) return;
    const std::int32_t* w = win.begin();
    launch_args(grid_launch(op, X.device, resample_key(X.dtype, mode, align, imode, op), g), {X.data, Y.data, aux},
                {C, hi, wi, ho, wo, w[0], w[1], w[2], w[3], w[4], w[5]});
}

void resample(const char* op, const Tensor& X, int N, int C, int hi, int wi, int ho, int wo, std::uint32_t mode,
              std::uint32_t align, std::uint32_t imode, Tensor& Y) {
    require_fp(X.dtype, op);
    check_nchw(op, X, N, C, hi, wi);
    ensure_out(Y, N, static_cast<long long>(C) * ho * wo, X.dtype, op);
    resample_launch(op, X, mode, align, imode, N, C, hi, wi, ho, wo, nullptr, Y);
}

// Remap kernel: X (images, cin, hi, wi) -> Y (images, c, ho, wo).
void remap(const char* op, const Tensor& X, std::uint32_t mode, int images, int c, int cin, int hi, int wi, int ho,
           int wo, std::initializer_list<std::int32_t> a, Tensor& Y) {
    Grid g;
    if (!plane_grid(std::uint64_t(ho) * wo, c, images, g, op)) return;
    std::int32_t v[7] = {};
    std::copy(a.begin(), a.end(), v);
    launch_args(grid_launch(op, X.device, remap_key(X.dtype, mode, op), g), {X.data, Y.data, nullptr},
                {c, cin, hi, wi, ho, wo, v[0], v[1], v[2], v[3], v[4], v[5], v[6]});
}

// Row gather / scatter through the Remap kernel, 65535 rows a dispatch:
// gather reads X[Idx[m]] into Y[m], scatter writes Y[m] to X[Idx[m]].
void rows(const char* op, std::uint32_t mode, const Tensor& src, Tensor& dst, const Tensor& Idx, int M, int C,
          int x_rows, bool gather) {
    const MirKey key = remap_key(src.dtype, mode, op);
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(src.dtype));
    const char* idx = static_cast<const char*>(Idx.data);
    for (int m0 = 0; m0 < M; m0 += 65535) {
        Grid g;
        if (!plane_grid(static_cast<std::uint64_t>(C), 1, std::min(65535, M - m0), g, op)) break;
        const std::size_t row_ofs = static_cast<std::size_t>(m0) * C * es;
        const void* x = gather ? src.data : static_cast<const char*>(src.data) + row_ofs;
        void* y = gather ? static_cast<char*>(dst.data) + row_ofs : dst.data;
        launch_args(grid_launch(op, src.device, key, g), {x, y, idx + static_cast<std::size_t>(m0) * 4u},
                    {1, 1, 1, C, 1, C, x_rows, 0, 0, 0, 0, 0, 0});
    }
}

void check_interp(const char* op, int N, int C, int H_in, int W_in, int H_out, int W_out, int mode) {
    need(op, N >= 0 && C >= 0 && H_in >= 0 && W_in >= 0 && H_out >= 0 && W_out >= 0,
         "N, C, H_in, W_in, H_out, W_out must be non-negative");
    need(op, mode >= 0 && mode <= 3,
         "mode must be 0 (nearest), 1 (bilinear), 2 (bicubic a=-0.5, PIL), or 3 (bicubic a=-0.75, torch)");
    need(op, !((H_out > 0 && H_in == 0) || (W_out > 0 && W_in == 0)),
         "input spatial dims must be > 0 when output spatial dims are > 0");
}

void check_pad(const char* op, int H, int W, int pad_top, int pad_bottom, int pad_left, int pad_right, int mode) {
    need(op, pad_top >= 0 && pad_bottom >= 0 && pad_left >= 0 && pad_right >= 0, "pad counts must be >=0");
    need(op, mode >= 0 && mode <= 2, "mode must be 0 (zero), 1 (reflect) or 2 (replicate)");
    if (mode == 1) {
        need(op, pad_top < H && pad_bottom < H, "reflect padding requires pad_top and pad_bottom < H");
        need(op, pad_left < W && pad_right < W, "reflect padding requires pad_left and pad_right < W");
    }
}

}  // namespace

// ─── fixed 2x resamples ────────────────────────────────────────────────────

void upsample_nearest_2x(const Tensor& X, int N, int C, int H, int W, Tensor& Y) {
    constexpr const char* op = "upsample_nearest_2x";
    require_fp(X.dtype, op);
    check_nchw(op, X, N, C, H, W);
    ensure_out(Y, N, 4LL * C * H * W, X.dtype, op);
    remap(op, X, RM_UP2, N, C, C, H, W, 2 * H, 2 * W, {}, Y);
}

void upsample_bilinear_2x(const Tensor& X, int N, int C, int H, int W, Tensor& Y) {
    resample("upsample_bilinear_2x", X, N, C, H, W, 2 * H, 2 * W, RS_INTERP, 0, 1, Y);
}

void downsample_avg_2x(const Tensor& X, int N, int C, int H, int W, Tensor& Y) {
    constexpr const char* op = "downsample_avg_2x";
    need(op, H % 2 == 0 && W % 2 == 0, "H and W must be even");
    resample(op, X, N, C, H, W, H / 2, W / 2, RS_DOWN_AVG2, 0, 0, Y);
}

void upsample_nearest_2x_backward(const Tensor& dY, int N, int C, int H, int W, Tensor& dX) {
    resample("upsample_nearest_2x_backward", dY, N, C, 2 * H, 2 * W, H, W, RS_UP_NEAREST2_BWD, 0, 0, dX);
}

void downsample_avg_2x_backward(const Tensor& dY, int N, int C, int H, int W, Tensor& dX) {
    constexpr const char* op = "downsample_avg_2x_backward";
    need(op, H % 2 == 0 && W % 2 == 0, "H and W must be even");
    resample(op, dY, N, C, H / 2, W / 2, H, W, RS_DOWN_AVG2_BWD, 0, 0, dX);
}

// ─── arbitrary-scale interpolation ─────────────────────────────────────────

void interp2d_forward(const Tensor& X, int N, int C, int H_in, int W_in, int H_out, int W_out, int mode, Tensor& Y) {
    constexpr const char* op = "interp2d_forward";
    check_interp(op, N, C, H_in, W_in, H_out, W_out, mode);
    resample(op, X, N, C, H_in, W_in, H_out, W_out, RS_INTERP, 0, static_cast<std::uint32_t>(mode), Y);
}

void interp2d_align_corners_forward(const Tensor& X, int N, int C, int H_in, int W_in, int H_out, int W_out,
                                    int mode, Tensor& Y) {
    constexpr const char* op = "interp2d_align_corners_forward";
    check_interp(op, N, C, H_in, W_in, H_out, W_out, mode);
    resample(op, X, N, C, H_in, W_in, H_out, W_out, RS_INTERP, 1, static_cast<std::uint32_t>(mode), Y);
}

// ─── pooling ───────────────────────────────────────────────────────────────

void adaptive_avg_pool2d_forward(const Tensor& X, int N, int C, int H, int W, int H_out, int W_out, Tensor& Y) {
    constexpr const char* op = "adaptive_avg_pool2d_forward";
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, H_out >= 1 && W_out >= 1, "H_out and W_out must be >= 1");
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    resample(op, X, N, C, H, W, H_out, W_out, RS_ADAPTIVE_AVG, 0, 0, Y);
}

void max_pool2d_forward(const Tensor& X, int N, int C, int H, int W, int kH, int kW, int stride_h, int stride_w,
                        int pad_h, int pad_w, Tensor& Y, Tensor& Idx) {
    constexpr const char* op = "max_pool2d_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, kH >= 1 && kW >= 1, "kH and kW must be >= 1");
    need(op, stride_h >= 1 && stride_w >= 1, "strides must be >= 1");
    need(op, pad_h >= 0 && pad_w >= 0, "pads must be >= 0");
    need(op, kH <= H + 2 * pad_h && kW <= W + 2 * pad_w, "kernel larger than padded input");
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    const int Ho = (H + 2 * pad_h - kH) / stride_h + 1, Wo = (W + 2 * pad_w - kW) / stride_w + 1;
    const long long cols = static_cast<long long>(C) * Ho * Wo;
    ensure_out(Y, N, cols, X.dtype, op);
    ensure_out(Idx, N, cols, Dtype::INT32, op);
    if (N == 0) return;
    resample_launch(op, X, RS_MAXPOOL, 0, 0, N, C, H, W, Ho, Wo, Idx.data, Y,
                    {kH, kW, stride_h, stride_w, pad_h, pad_w});
}

void convex_upsample_forward(const Tensor& X, const Tensor& Mask, int N, int C, int H, int W, int scale, Tensor& Y) {
    constexpr const char* op = "convex_upsample_forward";
    require_fp(X.dtype, op);
    need(op, Mask.dtype == X.dtype, "Mask dtype must match X");
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, scale >= 1, "scale must be >=1");
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    need(op, Mask.rows == N && Mask.cols == 9LL * scale * scale * H * W, "Mask shape must be (N, 9*scale*scale*H*W)");
    const int Ho = scale * H, Wo = scale * W;
    ensure_out(Y, N, static_cast<long long>(C) * Ho * Wo, X.dtype, op);
    if (N == 0) return;
    resample_launch(op, X, RS_CONVEX, 0, 0, N, C, H, W, Ho, Wo, Mask.data, Y, {scale, 0, 0, 0, 0, 0});
}

// ─── gathers ───────────────────────────────────────────────────────────────

void pad2d_forward(const Tensor& X, int N, int C, int H, int W, int pad_top, int pad_bottom, int pad_left,
                   int pad_right, int mode, Tensor& Y) {
    constexpr const char* op = "pad2d_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    check_pad(op, H, W, pad_top, pad_bottom, pad_left, pad_right, mode);
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    const int Hp = H + pad_top + pad_bottom, Wp = W + pad_left + pad_right;
    ensure_out(Y, N, static_cast<long long>(C) * Hp * Wp, X.dtype, op);
    remap(op, X, RM_PAD, N, C, C, H, W, Hp, Wp, {pad_top, pad_left, mode}, Y);
}

void slice2d_forward(const Tensor& X, int N, int C, int H, int W, int h0, int w0, int H_out, int W_out, Tensor& Y) {
    constexpr const char* op = "slice2d_forward";
    require_fp(X.dtype, op);
    need(op, C >= 1 && N >= 0 && H >= 0 && W >= 0, "C must be >=1; N, H, W must be >=0");
    need(op, H_out >= 0 && W_out >= 0, "H_out and W_out must be >=0");
    need(op, h0 >= 0 && w0 >= 0, "h0 and w0 must be >=0");
    need(op, h0 + H_out <= H, "h0 + H_out must be <= H");
    need(op, w0 + W_out <= W, "w0 + W_out must be <= W");
    check_nchw(op, X, N, C, H, W);
    ensure_out(Y, N, static_cast<long long>(C) * H_out * W_out, X.dtype, op);
    remap(op, X, RM_SLICE, N, C, C, H, W, H_out, W_out, {h0, w0}, Y);
}

// dX = dY placed at (h0, w0) in a zero (H, W) plane: zero padding.
void slice2d_backward(const Tensor& dY, int N, int C, int H, int W, int h0, int w0, int H_out, int W_out, Tensor& dX) {
    constexpr const char* op = "slice2d_backward";
    require_fp(dY.dtype, op);
    need(op, C >= 1 && N >= 0 && H >= 0 && W >= 0, "C must be >=1; N, H, W must be >=0");
    need(op, H_out >= 0 && W_out >= 0, "H_out and W_out must be >=0");
    need(op, h0 >= 0 && w0 >= 0, "h0 and w0 must be >=0");
    need(op, h0 + H_out <= H && w0 + W_out <= W, "slice outside the plane");
    check_nchw(op, dY, N, C, H_out, W_out);
    ensure_out(dX, N, static_cast<long long>(C) * H * W, dY.dtype, op);
    if (H_out == 0 || W_out == 0) {
        dX.zero();
        return;
    }
    remap(op, dY, RM_PAD, N, C, C, H_out, W_out, H, W, {h0, w0}, dX);
}

void unfold2d_forward(const Tensor& X, int N, int C, int H, int W, int kH, int kW, int stride_h, int stride_w,
                      int pad_top, int pad_bottom, int pad_left, int pad_right, int mode, Tensor& Y) {
    constexpr const char* op = "unfold2d_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, kH >= 1 && kW >= 1, "kH/kW must be >=1");
    need(op, stride_h >= 1 && stride_w >= 1, "stride must be >=1");
    need(op, pad_top >= 0 && pad_bottom >= 0 && pad_left >= 0 && pad_right >= 0, "pad counts must be >=0");
    need(op, mode >= 0 && mode <= 2, "mode must be 0 (zero), 1 (reflect) or 2 (replicate)");
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    const int Ho = (H + pad_top + pad_bottom - kH) / stride_h + 1;
    const int Wo = (W + pad_left + pad_right - kW) / stride_w + 1;
    need(op, H + pad_top + pad_bottom >= kH && W + pad_left + pad_right >= kW && Ho > 0 && Wo > 0,
         "kernel/padding/stride yield empty output");
    const long long co = static_cast<long long>(C) * kH * kW;
    ensure_out(Y, N, co * Ho * Wo, X.dtype, op);
    remap(op, X, RM_UNFOLD, N, static_cast<int>(co), C, H, W, Ho, Wo,
          {kH, kW, stride_h, stride_w, pad_top, pad_left, mode}, Y);
}

void window_partition_forward(const Tensor& X, int N, int C, int H, int W, int window, Tensor& Y) {
    constexpr const char* op = "window_partition_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, window >= 1, "window must be >=1");
    need(op, H % window == 0 && W % window == 0, "H and W must be multiples of window (use pad2d first if needed)");
    need(op, X.rows == N && X.cols == C * H * W, "X shape must be (N, C*H*W)");
    const int nh = H / window, nw = W / window;
    ensure_out(Y, static_cast<long long>(N) * nh * nw, static_cast<long long>(C) * window * window, X.dtype, op);
    remap(op, X, RM_WIN_PART, N * nh * nw, C, C, H, W, window, window, {window, nh, nw}, Y);
}

void window_reverse_forward(const Tensor& X, int N, int C, int H, int W, int window, Tensor& Y) {
    constexpr const char* op = "window_reverse_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, window >= 1, "window must be >=1");
    need(op, H % window == 0 && W % window == 0, "H and W must be multiples of window (use pad2d first if needed)");
    const int nh = H / window, nw = W / window;
    need(op, X.rows == static_cast<long long>(N) * nh * nw && X.cols == C * window * window,
         "X shape must be (N*nw_h*nw_w, C*window*window)");
    ensure_out(Y, N, static_cast<long long>(C) * H * W, X.dtype, op);
    remap(op, X, RM_WIN_REV, N, C, C, window, window, H, W, {window, nh, nw}, Y);
}

void spatial_merge_2x2_forward(const Tensor& X, int N, int C, int H, int W, bool channel_major, Tensor& Y) {
    constexpr const char* op = "spatial_merge_2x2_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 0 && H >= 0 && W >= 0, "negative dimension");
    need(op, H % 2 == 0 && W % 2 == 0, "H and W must be even");
    check_nchw(op, X, N, C, H, W);
    ensure_out(Y, N, static_cast<long long>(C) * H * W, X.dtype, op);
    remap(op, X, RM_MERGE2, N, 4 * C, C, H, W, H / 2, W / 2, {channel_major ? 1 : 0}, Y);
}

void pixel_shuffle_upsample_2x_forward(const Tensor& X, int N, int C_in, int H, int W, int C_out, Tensor& Y) {
    constexpr const char* op = "pixel_shuffle_upsample_2x_forward";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C_in > 0 && H >= 0 && W >= 0 && C_out > 0, "bad dimension");
    need(op, (4 * C_out) % C_in == 0, "C_in must divide 4*C_out");
    check_nchw(op, X, N, C_in, H, W);
    ensure_out(Y, N, 4LL * C_out * H * W, X.dtype, op);
    remap(op, X, RM_PSHUF, N, C_out, C_in, H, W, 2 * H, 2 * W, {(4 * C_out) / C_in}, Y);
}

void patch_unpack_forward(const Tensor& tokens, int hp, int wp, int P, int C_total, int C_keep, bool channel_major,
                          Tensor& Y) {
    constexpr const char* op = "patch_unpack_forward";
    require_fp(tokens.dtype, op);
    need(op, hp >= 0 && wp >= 0 && P > 0 && C_total > 0 && C_keep > 0 && C_keep <= C_total, "bad dimension");
    need(op, tokens.rows == hp * wp && tokens.cols == P * P * C_total, "tokens shape mismatch");
    const int H = hp * P, W = wp * P;
    ensure_out(Y, 1, static_cast<long long>(C_keep) * H * W, tokens.dtype, op);
    if (hp * wp == 0) return;
    remap(op, tokens, RM_PATCH, 1, C_keep, C_total, 1, 1, H, W, {P, C_total, channel_major ? 1 : 0, wp}, Y);
}

void gather_rows(const Tensor& X, const Tensor& Idx, Tensor& Y) {
    constexpr const char* op = "gather_rows";
    need(op, Idx.dtype == Dtype::INT32, "Idx must be INT32");
    need(op, Idx.cols == 1, "Idx must be (M, 1)");
    const int M = Idx.rows, C = X.cols;
    ensure_out(Y, M, C, X.dtype, op);
    if (M == 0 || C == 0) return;
    need(op, X.rows > 0, "X has no rows");
    rows(op, RM_GATHER_ROWS, X, Y, Idx, M, C, X.rows, true);
}

void scatter_rows(const Tensor& Y, const Tensor& Idx, Tensor& X) {
    constexpr const char* op = "scatter_rows";
    need(op, Idx.dtype == Dtype::INT32, "Idx must be INT32");
    need(op, Idx.cols == 1, "Idx must be (M, 1)");
    const int M = Idx.rows;
    need(op, Y.rows == M, "Y.rows must equal Idx.rows");
    need(op, X.dtype == Y.dtype, "X dtype must match Y");
    need(op, X.cols == Y.cols, "X.cols must equal Y.cols");
    const int C = Y.cols;
    if (M == 0 || C == 0) return;
    rows(op, RM_SCATTER_ROWS, Y, X, Idx, M, C, X.rows, false);
}

// ─── backwards ─────────────────────────────────────────────────────────────

namespace {

// dX (N, C H W) in dY's dtype; false when there is nothing to compute.
bool prepare_bwd(const char* op, const Tensor& dY, int N, int C, int H, int W, int Ho, int Wo, Tensor& dX) {
    require_fp(dY.dtype, op);
    need(op, dY.rows == N && dY.cols == static_cast<long long>(C) * Ho * Wo, "dY shape must be (N, C*H_out*W_out)");
    const long long cols = static_cast<long long>(C) * H * W;
    need(op, cols <= 0x7fffffffLL && N * cols <= 0xffffffffLL && N * static_cast<long long>(C) * Ho * Wo <= 0xffffffffLL,
         "tensor too large");
    if (dX.data == nullptr) dX.device = dY.device;
    if (dX.rows != N || dX.cols != cols || dX.dtype != dY.dtype) dX.resize(N, static_cast<int>(cols), dY.dtype);
    return N > 0 && cols > 0;
}

void resample_bwd(const char* op, std::uint32_t mode, std::uint32_t imode, const Tensor& dY, const void* aux,
                  void* out, std::uint32_t items, int N, int C, int H, int W, int Ho, int Wo, int pt = 0, int pl = 0) {
    launch_args(launch_1d(op, dY.device,
                          MirKey{MirKind::ResampleBwd, mode, dY.dtype, dY.dtype, 1, Dtype::FP32,
                                 static_cast<std::uint8_t>(imode)},
                          kernels::groups_1d(items, 1)),
                {dY.data, out, aux}, {N * C, H, W, Ho, Wo, pt, pl});
}

void run_bwd(const char* op, std::uint32_t mode, std::uint32_t imode, const Tensor& dY, int N, int C, int H, int W,
             int Ho, int Wo, Tensor& dX, int pt = 0, int pl = 0) {
    const std::uint32_t total = static_cast<std::uint32_t>(N * C) * static_cast<std::uint32_t>(H) *
                                static_cast<std::uint32_t>(W);
    resample_bwd(op, mode, imode, dY, nullptr, dX.data, total, N, C, H, W, Ho, Wo, pt, pl);
}

}  // namespace

void interp2d_backward(const Tensor& dY, int N, int C, int H_in, int W_in, int H_out, int W_out, int mode,
                       Tensor& dX) {
    constexpr const char* op = "interp2d_backward";
    need(op, N >= 0 && C >= 0 && H_in >= 0 && W_in >= 0 && H_out >= 0 && W_out >= 0,
         "N, C, H_in, W_in, H_out, W_out must be non-negative");
    need(op, mode >= 0 && mode <= 3, "mode must be 0 (nearest), 1 (bilinear), 2 or 3 (bicubic)");
    if (mode >= 2) fail(op, "bicubic backward is not implemented — mode must be 0 (nearest) or 1 (bilinear)");
    need(op, !((H_out > 0 && H_in == 0) || (W_out > 0 && W_in == 0)),
         "input spatial dims must be > 0 when output spatial dims are > 0");
    if (!prepare_bwd(op, dY, N, C, H_in, W_in, H_out, W_out, dX)) return;
    if (H_out == 0 || W_out == 0) {
        dX.zero();
        return;
    }
    run_bwd(op, RB_INTERP, static_cast<std::uint32_t>(mode), dY, N, C, H_in, W_in, H_out, W_out, dX);
}

void upsample_bilinear_2x_backward(const Tensor& dY, int N, int C, int H, int W, Tensor& dX) {
    constexpr const char* op = "upsample_bilinear_2x_backward";
    need(op, N >= 0 && C >= 0 && H >= 0 && W >= 0, "bad dimension");
    if (!prepare_bwd(op, dY, N, C, H, W, 2 * H, 2 * W, dX)) return;
    run_bwd(op, RB_INTERP, 1, dY, N, C, H, W, 2 * H, 2 * W, dX);
}

void pad2d_backward(const Tensor& dY, int N, int C, int H, int W, int pad_top, int pad_bottom, int pad_left,
                    int pad_right, int mode, Tensor& dX) {
    constexpr const char* op = "pad2d_backward";
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    check_pad(op, H, W, pad_top, pad_bottom, pad_left, pad_right, mode);
    const int Ho = H + pad_top + pad_bottom, Wo = W + pad_left + pad_right;
    if (!prepare_bwd(op, dY, N, C, H, W, Ho, Wo, dX)) return;
    run_bwd(op, RB_PAD, static_cast<std::uint32_t>(mode), dY, N, C, H, W, Ho, Wo, dX, pad_top, pad_left);
}

void adaptive_avg_pool2d_backward(const Tensor& dY, int N, int C, int H, int W, int H_out, int W_out, Tensor& dX) {
    constexpr const char* op = "adaptive_avg_pool2d_backward";
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, H_out >= 1 && W_out >= 1, "H_out and W_out must be >= 1");
    if (!prepare_bwd(op, dY, N, C, H, W, H_out, W_out, dX)) return;
    run_bwd(op, RB_ADAPTIVE, 0, dY, N, C, H, W, H_out, W_out, dX);
}

void max_pool2d_backward(const Tensor& dY, const Tensor& Idx, int N, int C, int H, int W, int H_out, int W_out,
                         Tensor& dX) {
    constexpr const char* op = "max_pool2d_backward";
    need(op, Idx.dtype == Dtype::INT32, "Idx must be INT32 (as produced by max_pool2d_forward)");
    need(op, N >= 0 && C >= 1 && H >= 1 && W >= 1, "C/H/W must be >=1 and N >=0");
    need(op, H_out >= 0 && W_out >= 0, "H_out and W_out must be >= 0");
    need(op, Idx.rows == N && Idx.cols == static_cast<long long>(C) * H_out * W_out,
         "Idx shape must be (N, C*H_out*W_out)");
    if (!prepare_bwd(op, dY, N, C, H, W, H_out, W_out, dX)) return;
    // The walk accumulates in FP32: dX itself, or a scratch cast into it.
    const bool f32 = dY.dtype == Dtype::FP32;
    Tensor acc = f32 ? Tensor() : Tensor::empty_on(dY.device, N, C * H * W, Dtype::FP32);
    Tensor& out = f32 ? dX : acc;
    resample_bwd(op, RB_MAXPOOL, 0, dY, Idx.data, out.data, static_cast<std::uint32_t>(N * C), N, C, H, W, H_out,
                 W_out);
    if (!f32) cast(acc, dX, dY.dtype);
}

void permute_forward(const Tensor& X, const int* dims, const int* perm, int ndim, Tensor& Y) {
    constexpr const char* op = "permute_forward";
    need(op, ndim >= 1 && ndim <= 5, "ndim must be in [1, 5]");
    need(op, dims != nullptr && perm != nullptr, "dims and perm must be non-null");
    int d5[5] = {1, 1, 1, 1, 1};
    int p5[5] = {0, 1, 2, 3, 4};
    bool seen[5] = {};
    const int lead = 5 - ndim;
    long long total = 1;
    for (int i = 0; i < ndim; ++i) {
        need(op, dims[i] >= 0, "dims must be non-negative");
        need(op, perm[i] >= 0 && perm[i] < ndim && !seen[perm[i]], "perm must be a valid permutation");
        seen[perm[i]] = true;
        d5[lead + i] = dims[i];
        p5[lead + i] = lead + perm[i];
        total *= dims[i];
    }
    need(op, total == X.size(), "product of dims must equal X.size()");
    int in_stride[5] = {};
    in_stride[4] = 1;
    for (int i = 3; i >= 0; --i) in_stride[i] = in_stride[i + 1] * d5[i + 1];
    int out_d[5] = {};
    int s_perm[5] = {};
    for (int i = 0; i < 5; ++i) {
        out_d[i] = d5[p5[i]];
        s_perm[i] = in_stride[p5[i]];
    }
    const long long out_rows = (ndim == 1) ? 1 : out_d[lead];
    const long long out_cols = (out_rows > 0) ? (total / out_rows) : 0;
    ensure_out(Y, out_rows, out_cols, X.dtype, op);
    if (total == 0) return;
    need(op, total <= 0x7fffffffLL, "tensor too large for permute");
    remap(op, X, RM_PERMUTE, 1, 1, 1, out_d[1], out_d[2], 1, static_cast<int>(total),
          {out_d[3], out_d[4], s_perm[0], s_perm[1], s_perm[2], s_perm[3], s_perm[4]}, Y);
}

void pad3d_forward(const Tensor& X, int N, int C, int T, int H, int W,
                   int pt0, int pt1, int ph0, int ph1, int pw0, int pw1, int mode, Tensor& Y) {
    constexpr const char* op = "pad3d_forward";
    need(op, N >= 0 && C >= 0 && T >= 0 && H >= 0 && W >= 0, "negative dimension");
    need(op, pt0 >= 0 && pt1 >= 0 && ph0 >= 0 && ph1 >= 0 && pw0 >= 0 && pw1 >= 0, "pad counts must be >= 0");
    need(op, mode >= 0 && mode <= 2, "mode must be 0 (zero), 1 (reflect), or 2 (replicate)");
    if (mode == 1) {
        need(op, pt0 < T && pt1 < T && ph0 < H && ph1 < H && pw0 < W && pw1 < W,
             "reflect padding requires pad < dim");
    }
    need(op, X.size() >= static_cast<long long>(N) * C * T * H * W, "X is smaller than N*C*T*H*W");
    const int To = T + pt0 + pt1;
    const int Ho = H + ph0 + ph1;
    const int Wo = W + pw0 + pw1;
    ensure_out(Y, N, static_cast<long long>(C) * To * Ho * Wo, X.dtype, op);
    if (N == 0 || C == 0 || To == 0 || Ho == 0 || Wo == 0) return;
    remap(op, X, RM_PAD3D, N * C, To, T, H, W, Ho, Wo, {pt0, ph0, pw0, mode}, Y);
}

void upsample_nearest_3d(const Tensor& X, int N, int C, int T, int H, int W,
                         int st, int sh, int sw, Tensor& Y) {
    constexpr const char* op = "upsample_nearest_3d";
    need(op, N >= 0 && C >= 0 && T >= 0 && H >= 0 && W >= 0, "negative dimension");
    need(op, st >= 1 && sh >= 1 && sw >= 1, "scales must be >= 1");
    need(op, X.size() >= static_cast<long long>(N) * C * T * H * W, "X is smaller than N*C*T*H*W");
    const int To = T * st, Ho = H * sh, Wo = W * sw;
    ensure_out(Y, N, static_cast<long long>(C) * To * Ho * Wo, X.dtype, op);
    if (N == 0 || C == 0 || To == 0 || Ho == 0 || Wo == 0) return;
    remap(op, X, RM_UP3D, N * C, To, T, H, W, Ho, Wo, {st, sh, sw}, Y);
}

void downsample_avg_3d(const Tensor& X, int N, int C, int T, int H, int W,
                       int st, int sh, int sw, Tensor& Y) {
    constexpr const char* op = "downsample_avg_3d";
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 0 && T >= 0 && H >= 0 && W >= 0, "negative dimension");
    need(op, st >= 1 && sh >= 1 && sw >= 1, "strides must be >= 1");
    need(op, (T % st) == 0 && (H % sh) == 0 && (W % sw) == 0, "strides must divide T, H, W");
    need(op, X.size() >= static_cast<long long>(N) * C * T * H * W, "X is smaller than N*C*T*H*W");
    const int To = T / st, Ho = H / sh, Wo = W / sw;
    ensure_out(Y, N, static_cast<long long>(C) * To * Ho * Wo, X.dtype, op);
    if (N == 0 || C == 0 || To == 0 || Ho == 0 || Wo == 0) return;
    resample_launch(op, X, RS_DOWN_AVG3D, 0, 0, N * C, To, H, W, Ho, Wo, nullptr, Y, {T, st, sh, sw, 0, 0});
}

void fill_vtable_spatial(detail::OpsVTable& v) {
    fill(v.upsample_nearest_2x, &upsample_nearest_2x);
    fill(v.upsample_bilinear_2x, &upsample_bilinear_2x);
    fill(v.downsample_avg_2x, &downsample_avg_2x);
    fill(v.upsample_nearest_2x_backward, &upsample_nearest_2x_backward);
    fill(v.downsample_avg_2x_backward, &downsample_avg_2x_backward);
    fill(v.interp2d_forward, &interp2d_forward);
    fill(v.interp2d_align_corners_forward, &interp2d_align_corners_forward);
    fill(v.adaptive_avg_pool2d_forward, &adaptive_avg_pool2d_forward);
    fill(v.max_pool2d_forward, &max_pool2d_forward);
    fill(v.convex_upsample_forward, &convex_upsample_forward);
    fill(v.pad2d_forward, &pad2d_forward);
    fill(v.slice2d_forward, &slice2d_forward);
    fill(v.slice2d_backward, &slice2d_backward);
    fill(v.unfold2d_forward, &unfold2d_forward);
    fill(v.window_partition_forward, &window_partition_forward);
    fill(v.window_reverse_forward, &window_reverse_forward);
    fill(v.spatial_merge_2x2_forward, &spatial_merge_2x2_forward);
    fill(v.pixel_shuffle_upsample_2x_forward, &pixel_shuffle_upsample_2x_forward);
    fill(v.patch_unpack_forward, &patch_unpack_forward);
    fill(v.gather_rows, &gather_rows);
    fill(v.scatter_rows, &scatter_rows);
    fill(v.interp2d_backward, &interp2d_backward);
    fill(v.upsample_bilinear_2x_backward, &upsample_bilinear_2x_backward);
    fill(v.pad2d_backward, &pad2d_backward);
    fill(v.adaptive_avg_pool2d_backward, &adaptive_avg_pool2d_backward);
    fill(v.max_pool2d_backward, &max_pool2d_backward);
    fill(v.permute_forward, &permute_forward);
    fill(v.pad3d_forward, &pad3d_forward);
    fill(v.upsample_nearest_3d, &upsample_nearest_3d);
    fill(v.downsample_avg_3d, &downsample_avg_3d);
}

}  // namespace brotensor::gpu
