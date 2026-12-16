// Convolutions on every GPU backend. conv2d_forward goes through gpu::conv2d
// (the backend's implicit GEMMs, else the direct kernel); conv3d_forward is
// one GEMM when the kernel covers the whole input (a patch embedding) and the
// direct kernel otherwise; conv2d_backward_input is a GEMM for pointwise
// convolutions and the direct kernel's gather form otherwise; the bias
// gradients sum dY per channel (accumulated); conv_transpose2d_forward is a
// GEMM + overlap-add (ops_vision.cpp), the direct gather when one image's
// columns exceed the budget; its input / weight gradients are ordinary
// convolutions of dY. X, Wt and bias share a dtype (FP32 / FP16 / BF16), FP32
// accumulation, Y resized to (N, C_out * H_out * W_out) and overwritten.
// Kernels: src/kernels/mir_conv_direct.cpp, mir_gnorm.cpp (GN_BIAS_GRAD).

#include "common.h"
#include "conv.h"
#include "ops.h"
#include "quant.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

std::atomic<int> g_override{0};

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::int64_t tensor_numel(const Tensor& t) {
    return static_cast<std::int64_t>(t.rows) * static_cast<std::int64_t>(t.cols);
}

std::int64_t checked_prod(const char* op, std::initializer_list<std::int64_t> dims) {
    for (std::int64_t d : dims) {
        if (d < 0) fail(op, "negative dimension");
    }
    for (std::int64_t d : dims) {
        if (d == 0) return 0;
    }
    std::int64_t acc = 1;
    for (std::int64_t d : dims) {
        if (acc > std::numeric_limits<std::int64_t>::max() / d) {
            fail(op, "dimension product overflow");
        }
        acc *= d;
    }
    return acc;
}

int out_dim(const char* op, int in, int pad, int dil, int k, int stride) {
    const std::int64_t num = static_cast<std::int64_t>(in) + 2 * static_cast<std::int64_t>(pad)
                           - static_cast<std::int64_t>(dil) * static_cast<std::int64_t>(k - 1) - 1;
    if (num < 0) fail(op, "non-positive output shape");
    const std::int64_t out = num / static_cast<std::int64_t>(stride) + 1;
    if (out <= 0 || out > std::numeric_limits<int>::max()) fail(op, "output shape out of range");
    return static_cast<int>(out);
}

void check_same_dtype(const char* op, const Tensor& X, const Tensor& Wt, const Tensor* bias) {
    require_fp(X.dtype, op);
    if (Wt.dtype != X.dtype) fail(op, "Wt dtype must match X");
    if (bias && bias->dtype != X.dtype) fail(op, "bias dtype must match X");
}

void resize_on(Tensor& t, Device dev, int r, long long c, Dtype dt, const char* op) {
    need(op, c <= 0x7fffffffLL, "output too large");
    if (t.data == nullptr) t.device = dev;
    ensure(t, r, static_cast<int>(c), dt);
}

// The direct kernel: one thread per output element. mode bit 0: the gather
// (transposed) form; bits 4-7: the activation.
struct Direct {
    const void* x = nullptr;
    const void* w = nullptr;
    void* y = nullptr;
    const void* bias = nullptr;
    int n = 0, cin = 0, t = 1, h = 0, wd = 0, cout = 0, to = 1, ho = 0, wo = 0;
    int kt = 1, kh = 1, kw = 1, st = 1, sh = 1, sw = 1, pt = 0, ph = 0, pw = 0, dt = 1, dh = 1, dw = 1;
    int groups = 1;
};

void direct(const char* op, Device dev, std::uint32_t mode, Dtype dt, const Direct& d) {
    const std::int64_t total64 = checked_prod(op, {d.n, d.cout, d.to, d.ho, d.wo});
    if (total64 == 0) return;
    const auto total = static_cast<std::uint64_t>(total64);
    if (total > 0xffffffffULL) fail(op, "output too large for one dispatch");
    const auto gx = static_cast<std::uint32_t>(std::clamp<std::uint64_t>((total + 255u) / 256u, 1u, 65535u));
    const Launch l = launch_1d(op, dev,
                               MirKey{MirKind::ConvDirect, mode, dt, Dtype::FP32, 1, Dtype::FP32,
                                      static_cast<std::uint8_t>(d.bias ? 1u : 0u)},
                               gx);
    launch_args(l, {d.x, d.w, d.y, d.bias},
                {d.n, d.cin, d.t, d.h, d.wd, d.cout, d.to, d.ho, d.wo, d.kt, d.kh, d.kw, d.st, d.sh, d.sw, d.pt, d.ph,
                 d.pw, d.dt, d.dh, d.dw, d.groups});
}

bool pointwise(int kH, int kW, int sh, int sw, int ph, int pw, int groups) {
    return kH == 1 && kW == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 && groups == 1;
}

}  // namespace

void set_conv_override(int mode) { g_override.store(mode, std::memory_order_relaxed); }
int conv_override() { return g_override.load(std::memory_order_relaxed); }

void conv2d(Conv2d p) {
    if (p.groups < 1 || p.cin % p.groups != 0 || p.cout % p.groups != 0) {
        fail(p.op, "groups must be >= 1 and divide both C_in and C_out");
    }
    if (p.kh < 1 || p.kw < 1 || p.sh < 1 || p.sw < 1 || p.dh < 1 || p.dw < 1 || p.ph < 0 || p.pw < 0) {
        fail(p.op, "kernel, stride and dilation must be >= 1 and padding >= 0");
    }
    p.ho = out_dim(p.op, p.h, p.ph, p.dh, p.kh, p.sh);
    p.wo = out_dim(p.op, p.wd, p.pw, p.dw, p.kw, p.sw);
    if (p.ho <= 0 || p.wo <= 0) fail(p.op, "non-positive output shape");
    if (p.n == 0) return;
    if (conv_override() != 2) {
        if (const ConvFn fn = conv_entry(p.dev); fn && fn(p)) return;
    }
    if (p.scale) {
        // INT8 weights the backend has no kernel for: the convolution on an
        // FP16 copy of the (small) weight.
        QuantLinear q;
        q.op = p.op;
        q.dev = p.dev;
        q.fmt = QF_INT8;
        q.w = p.w;
        q.scale = p.scale;
        q.rows = p.cout;
        const std::int64_t k64 = checked_prod(p.op, {p.cin / p.groups, p.kh, p.kw});
        need(p.op, k64 <= std::numeric_limits<int>::max(), "weight columns overflow");
        q.k = static_cast<int>(k64);
        q.rowbytes = static_cast<std::uint32_t>(q.k);
        Tensor w16 = Tensor::empty_on(p.dev, q.rows, q.k, Dtype::FP16);
        dequant(q, w16.data);
        p.w = w16.data;
        p.scale = nullptr;
        conv2d(p);
        return;
    }
    if (p.accum) {
        // The direct kernel stores: it writes a temporary that is added in.
        const std::int64_t cols64 = checked_prod(p.op, {p.cout, p.ho, p.wo});
        need(p.op, cols64 <= std::numeric_limits<int>::max(), "output too large");
        const int cols = static_cast<int>(cols64);
        Tensor r = Tensor::empty_on(p.dev, p.n, cols, p.dt);
        Tensor y = Tensor::view(p.dev, p.y, p.n, cols, p.dt);
        p.y = r.data;
        p.accum = false;
        conv2d(p);
        add_inplace(y, r);
        return;
    }
    Direct d;
    d.x = p.x; d.w = p.w; d.y = p.y; d.bias = p.bias;
    d.n = p.n; d.cin = p.cin; d.h = p.h; d.wd = p.wd; d.cout = p.cout; d.ho = p.ho; d.wo = p.wo;
    d.kh = p.kh; d.kw = p.kw; d.sh = p.sh; d.sw = p.sw; d.ph = p.ph; d.pw = p.pw; d.dh = p.dh; d.dw = p.dw;
    d.groups = p.groups;
    direct(p.op, p.dev, static_cast<std::uint32_t>(p.act & 0x0f) << 4, p.dt, d);
}

void conv2d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W, int C_out,
                    int kH, int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                    Tensor& Y) {
    const char* op = "conv2d_forward";
    check_same_dtype(op, X, Wt, bias);
    need(op, N >= 0 && C_in > 0 && H > 0 && W > 0 && C_out > 0, "bad dimension");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >= 1 and divide both C_in and C_out");
    need(op, kH >= 1 && kW >= 1 && stride_h >= 1 && stride_w >= 1 && dil_h >= 1 && dil_w >= 1 && pad_h >= 0 && pad_w >= 0,
         "kernel, stride and dilation must be >= 1 and padding >= 0");
    const int Ho = out_dim(op, H, pad_h, dil_h, kH, stride_h), Wo = out_dim(op, W, pad_w, dil_w, kW, stride_w);
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    need(op, tensor_numel(X) >= checked_prod(op, {N, C_in, H, W}), "X is smaller than N*C_in*H*W");
    need(op, tensor_numel(Wt) == checked_prod(op, {C_out, C_in / groups, kH, kW}),
         "Wt must have C_out*(C_in/groups)*kH*kW elements");
    need(op, !bias || tensor_numel(*bias) == C_out, "bias must have C_out elements");
    resize_on(Y, X.device, N, checked_prod(op, {C_out, Ho, Wo}), X.dtype, op);
    if (N == 0) return;
    Conv2d p;
    p.op = op;
    p.dev = X.device;
    p.dt = X.dtype;
    p.x = X.data; p.w = Wt.data; p.y = Y.data; p.bias = data(bias);
    p.n = N; p.cin = C_in; p.h = H; p.wd = W; p.cout = C_out; p.kh = kH; p.kw = kW;
    p.sh = stride_h; p.sw = stride_w; p.ph = pad_h; p.pw = pad_w; p.dh = dil_h; p.dw = dil_w; p.groups = groups;
    conv2d(p);
}

void conv3d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int T, int H, int W,
                    int C_out, int kT, int kH, int kW, int stride_t, int stride_h, int stride_w, int pad_t,
                    int pad_h, int pad_w, int dil_t, int dil_h, int dil_w, int groups, Tensor& Y) {
    const char* op = "conv3d_forward";
    check_same_dtype(op, X, Wt, bias);
    need(op, N >= 0 && C_in > 0 && T > 0 && H > 0 && W > 0 && C_out > 0, "bad dimension");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >= 1 and divide both C_in and C_out");
    need(op, kT >= 1 && kH >= 1 && kW >= 1 && stride_t >= 1 && stride_h >= 1 && stride_w >= 1 && dil_t >= 1 &&
                 dil_h >= 1 && dil_w >= 1 && pad_t >= 0 && pad_h >= 0 && pad_w >= 0,
         "kernel, stride and dilation must be >= 1 and padding >= 0");
    const int To = out_dim(op, T, pad_t, dil_t, kT, stride_t);
    const int Ho = out_dim(op, H, pad_h, dil_h, kH, stride_h);
    const int Wo = out_dim(op, W, pad_w, dil_w, kW, stride_w);
    need(op, To > 0 && Ho > 0 && Wo > 0, "non-positive output shape");
    const std::int64_t K = checked_prod(op, {C_in / groups, kT, kH, kW});
    need(op, K <= std::numeric_limits<int>::max(), "kernel size too large");
    need(op, tensor_numel(X) >= checked_prod(op, {N, C_in, T, H, W}), "X is smaller than N*C_in*T*H*W");
    need(op, tensor_numel(Wt) == checked_prod(op, {C_out, K}), "Wt must have C_out*(C_in/groups)*kT*kH*kW elements");
    need(op, !bias || tensor_numel(*bias) == C_out, "bias must have C_out elements");
    resize_on(Y, X.device, N, checked_prod(op, {C_out, To, Ho, Wo}), X.dtype, op);
    if (N == 0) return;
    // The kernel covers the whole input (a patch embedding: Qwen-VL's
    // (T, H, W) = (2, 14, 14) patches): Y (N, C_out) = X (N, K) Wt^T + bias.
    if (groups == 1 && kT == T && kH == H && kW == W && pad_t == 0 && pad_h == 0 && pad_w == 0) {
        Gemm g;
        g.op = op;
        g.dev = X.device;
        g.a = X.data; g.b = Wt.data; g.c = Y.data; g.bias = data(bias);
        g.da = g.db = g.dc = X.dtype;
        g.m = N; g.n = C_out; g.k = static_cast<int>(K);
        g.lda = static_cast<int>(K); g.ldb = static_cast<int>(K); g.ldc = C_out;
        gemm(g);
        return;
    }
    Direct d;
    d.x = X.data; d.w = Wt.data; d.y = Y.data; d.bias = data(bias);
    d.n = N; d.cin = C_in; d.t = T; d.h = H; d.wd = W; d.cout = C_out; d.to = To; d.ho = Ho; d.wo = Wo;
    d.kt = kT; d.kh = kH; d.kw = kW; d.st = stride_t; d.sh = stride_h; d.sw = stride_w;
    d.pt = pad_t; d.ph = pad_h; d.pw = pad_w; d.dt = dil_t; d.dh = dil_h; d.dw = dil_w; d.groups = groups;
    direct(op, X.device, 0, X.dtype, d);
}

// dX = the transposed convolution of dY with the same weights. Pointwise: one
// batched GEMM, dX_n (C_in, HW) = Wt^T dY_n. Otherwise the direct kernel's
// gather form with dY as its input (C_out channels), Wt read as (C_out, Cg_in,
// kH, kW), the output plane given (H, W) rather than derived.
void conv2d_backward_input(const Tensor& Wt, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                           int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                           Tensor& dX) {
    const char* op = "conv2d_backward_input";
    require_fp(dY.dtype, op);
    need(op, Wt.dtype == dY.dtype, "dY dtype must match Wt");
    need(op, N >= 0 && C_in > 0 && H > 0 && W > 0 && C_out > 0, "bad dimension");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >= 1 and divide both C_in and C_out");
    need(op, kH >= 1 && kW >= 1 && stride_h >= 1 && stride_w >= 1 && dil_h >= 1 && dil_w >= 1 && pad_h >= 0 &&
                 pad_w >= 0,
         "kernel, stride and dilation must be >= 1 and padding >= 0");
    const int Ho = out_dim(op, H, pad_h, dil_h, kH, stride_h), Wo = out_dim(op, W, pad_w, dil_w, kW, stride_w);
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    need(op, tensor_numel(Wt) == checked_prod(op, {C_out, C_in / groups, kH, kW}),
         "Wt must have C_out*(C_in/groups)*kH*kW elements");
    need(op, tensor_numel(dY) >= checked_prod(op, {N, C_out, Ho, Wo}), "dY is smaller than N*C_out*H_out*W_out");
    resize_on(dX, dY.device, N, checked_prod(op, {C_in, H, W}), dY.dtype, op);
    if (N == 0) return;
    if (pointwise(kH, kW, stride_h, stride_w, pad_h, pad_w, groups) && conv_override() != 2) {
        const int HW = H * W;
        Gemm g;
        g.op = op;
        g.dev = dY.device;
        g.a = Wt.data; g.ta = true; g.lda = C_in;
        g.b = dY.data; g.nb = true; g.ldb = HW;
        g.c = dX.data; g.ldc = HW;
        g.da = g.db = g.dc = dY.dtype;
        g.m = C_in; g.n = HW; g.k = C_out;
        g.batch = N;
        g.sa = 0;
        g.sb = static_cast<long long>(C_out) * HW;
        g.sc = static_cast<long long>(C_in) * HW;
        gemm(g);
        return;
    }
    Direct d;
    d.x = dY.data; d.w = Wt.data; d.y = dX.data;
    d.n = N; d.cin = C_out; d.h = Ho; d.wd = Wo; d.cout = C_in; d.ho = H; d.wo = W;
    d.kh = kH; d.kw = kW; d.sh = stride_h; d.sw = stride_w; d.ph = pad_h; d.pw = pad_w; d.dh = dil_h; d.dw = dil_w;
    d.groups = groups;
    direct(op, dY.device, 1, dY.dtype, d);
}

// dB[c] += sum over (n, hw) of dY[n, c, hw]; dB kept when it has C_out
// elements of dY's dtype, otherwise resized to (C_out, 1) and zeroed.
void conv2d_backward_bias(const Tensor& dY, int N, int C_out, int H_out, int W_out, Tensor& dB) {
    const char* op = "conv2d_backward_bias";
    require_fp(dY.dtype, op);
    need(op, N >= 0 && C_out > 0 && H_out >= 0 && W_out >= 0, "bad dimension");
    need(op, tensor_numel(dY) >= checked_prod(op, {N, C_out, H_out, W_out}), "dY is smaller than N*C_out*H_out*W_out");
    if (tensor_numel(dB) != C_out || dB.dtype != dY.dtype) {
        if (dB.data == nullptr) dB.device = dY.device;
        dB.resize(C_out, 1, dY.dtype);
        dB.zero();
    }
    const std::int64_t hw64 = checked_prod(op, {H_out, W_out});
    need(op, hw64 <= std::numeric_limits<int>::max(), "H_out*W_out overflow");
    if (N == 0 || hw64 == 0) return;
    const auto uc = static_cast<std::uint32_t>(C_out);
    Launch l = launch_1d(op, dY.device, MirKey{MirKind::Gnorm, GN_BIAS_GRAD, dY.dtype, dY.dtype, 1},
                         std::min<std::uint32_t>(uc, 65535));
    l.grid.y = (uc + 65534) / 65535;
    launch_args(l, {dY.data, dB.data, nullptr, nullptr, nullptr, nullptr, nullptr},
                {0, static_cast<int>(hw64), 0, 0, 0, 0, N, C_out}, {0.0f});
}

// ─── conv_transpose2d ──────────────────────────────────────────────────────

namespace {

struct CtGeom {
    int Ho, Wo;
};

CtGeom ct_check(const char* op, int N, int C_in, int H, int W, int C_out, int kH, int kW, int stride_h, int stride_w,
                int pad_h, int pad_w, int output_padding_h, int output_padding_w, int dil_h, int dil_w, int groups) {
    need(op, N >= 0 && C_in > 0 && H > 0 && W > 0 && C_out > 0, "bad dimension");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >= 1 and divide both C_in and C_out");
    need(op, kH >= 1 && kW >= 1 && stride_h >= 1 && stride_w >= 1 && dil_h >= 1 && dil_w >= 1 && pad_h >= 0 &&
                 pad_w >= 0 && output_padding_h >= 0 && output_padding_w >= 0,
         "kH/kW/stride/dilation >=1 and pad/output_padding >=0");
    need(op, output_padding_h < std::max(stride_h, dil_h) && output_padding_w < std::max(stride_w, dil_w),
         "output_padding must be smaller than stride or dilation");
    const std::int64_t Ho64 = static_cast<std::int64_t>(H - 1) * stride_h - 2 * static_cast<std::int64_t>(pad_h)
                            + static_cast<std::int64_t>(dil_h) * (kH - 1) + output_padding_h + 1;
    const std::int64_t Wo64 = static_cast<std::int64_t>(W - 1) * stride_w - 2 * static_cast<std::int64_t>(pad_w)
                            + static_cast<std::int64_t>(dil_w) * (kW - 1) + output_padding_w + 1;
    need(op, Ho64 > 0 && Wo64 > 0 && Ho64 <= std::numeric_limits<int>::max() && Wo64 <= std::numeric_limits<int>::max(),
         "invalid output spatial size");
    return {static_cast<int>(Ho64), static_cast<int>(Wo64)};
}

}  // namespace

void conv_transpose2d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W,
                              int C_out, int kH, int kW, int stride_h, int stride_w, int pad_h, int pad_w,
                              int output_padding_h, int output_padding_w, int dil_h, int dil_w, int groups,
                              Tensor& Y) {
    const char* op = "conv_transpose2d_forward";
    check_same_dtype(op, X, Wt, bias);
    const CtGeom g = ct_check(op, N, C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w, output_padding_h,
                              output_padding_w, dil_h, dil_w, groups);
    need(op, Wt.rows == C_in && static_cast<std::int64_t>(Wt.cols) == checked_prod(op, {C_out / groups, kH, kW}),
         "Wt shape must be (C_in, (C_out/groups)*kH*kW)");
    need(op, X.rows == N && static_cast<std::int64_t>(X.cols) == checked_prod(op, {C_in, H, W}),
         "X shape must be (N, C_in*H*W)");
    need(op, !bias || tensor_numel(*bias) == C_out, "bias shape must be (C_out, 1)");
    resize_on(Y, X.device, N, checked_prod(op, {C_out, g.Ho, g.Wo}), X.dtype, op);
    if (N == 0) return;
    if (conv_override() != 2 && conv_transpose2d_gemm(X, Wt, bias, N, C_in, H, W, C_out, kH, kW, stride_h, stride_w,
                                                      pad_h, pad_w, dil_h, dil_w, groups, g.Ho, g.Wo, Y)) {
        return;
    }
    Direct d;
    d.x = X.data; d.w = Wt.data; d.y = Y.data; d.bias = data(bias);
    d.n = N; d.cin = C_in; d.h = H; d.wd = W; d.cout = C_out; d.ho = g.Ho; d.wo = g.Wo;
    d.kh = kH; d.kw = kW; d.sh = stride_h; d.sw = stride_w; d.ph = pad_h; d.pw = pad_w; d.dh = dil_h; d.dw = dil_w;
    d.groups = groups;
    direct(op, X.device, 1, X.dtype, d);
}

void conv_transpose2d_backward_bias(const Tensor& dY, int N, int C_out, int H_out, int W_out, Tensor& dB) {
    conv2d_backward_bias(dY, N, C_out, H_out, W_out, dB);
}

// The input gradient is conv2d of dY with Wt read as OIHW weights (C_in
// outputs, C_out / groups inputs per group), cropped when output_padding
// reaches a stride.
void conv_transpose2d_backward_input(const Tensor& Wt, const Tensor& dY, int N, int C_in, int H, int W, int C_out,
                                     int kH, int kW, int stride_h, int stride_w, int pad_h, int pad_w,
                                     int output_padding_h, int output_padding_w, int dil_h, int dil_w, int groups,
                                     Tensor& dX) {
    const char* op = "conv_transpose2d_backward_input";
    check_same_dtype(op, dY, Wt, nullptr);
    const CtGeom g = ct_check(op, N, C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w, output_padding_h,
                              output_padding_w, dil_h, dil_w, groups);
    need(op, Wt.rows == C_in && static_cast<std::int64_t>(Wt.cols) == checked_prod(op, {C_out / groups, kH, kW}),
         "Wt shape must be (C_in, (C_out/groups)*kH*kW)");
    need(op, dY.rows == N && static_cast<std::int64_t>(dY.cols) == checked_prod(op, {C_out, g.Ho, g.Wo}),
         "dY shape must be (N, C_out*H_out*W_out)");
    resize_on(dX, dY.device, N, checked_prod(op, {C_in, H, W}), dY.dtype, op);
    if (N == 0) return;
    const int Hc = out_dim(op, g.Ho, pad_h, dil_h, kH, stride_h), Wc = out_dim(op, g.Wo, pad_w, dil_w, kW, stride_w);
    if (Hc == H && Wc == W) {
        conv2d_forward(dY, Wt, nullptr, N, C_out, g.Ho, g.Wo, C_in, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h,
                       dil_w, groups, dX);
        return;
    }
    Tensor full;
    full.device = dY.device;
    conv2d_forward(dY, Wt, nullptr, N, C_out, g.Ho, g.Wo, C_in, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                   groups, full);
    slice2d_forward(full, N, C_in, Hc, Wc, 0, 0, H, W, dX);
}

// The weight gradient is conv2d_backward_weight of that convolution with X as
// its output gradient (accumulated), X zero-padded at the bottom / right when
// the convolution's output is larger than X.
void conv_transpose2d_backward_weight(const Tensor& X, const Tensor& dY, int N, int C_in, int H, int W, int C_out,
                                      int kH, int kW, int stride_h, int stride_w, int pad_h, int pad_w,
                                      int output_padding_h, int output_padding_w, int dil_h, int dil_w, int groups,
                                      Tensor& dWt) {
    const char* op = "conv_transpose2d_backward_weight";
    check_same_dtype(op, X, dY, &dWt);
    const CtGeom g = ct_check(op, N, C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w, output_padding_h,
                              output_padding_w, dil_h, dil_w, groups);
    need(op, dWt.rows == C_in && static_cast<std::int64_t>(dWt.cols) == checked_prod(op, {C_out / groups, kH, kW}),
         "dWt shape must be (C_in, (C_out/groups)*kH*kW)");
    need(op, X.rows == N && static_cast<std::int64_t>(X.cols) == checked_prod(op, {C_in, H, W}),
         "X shape must be (N, C_in*H*W)");
    need(op, dY.rows == N && static_cast<std::int64_t>(dY.cols) == checked_prod(op, {C_out, g.Ho, g.Wo}),
         "dY shape must be (N, C_out*H_out*W_out)");
    if (N == 0) return;
    const int Hc = out_dim(op, g.Ho, pad_h, dil_h, kH, stride_h), Wc = out_dim(op, g.Wo, pad_w, dil_w, kW, stride_w);
    if (Hc == H && Wc == W) {
        conv2d_backward_weight(dY, X, N, C_out, g.Ho, g.Wo, C_in, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h,
                               dil_w, groups, dWt);
        return;
    }
    const std::int64_t xp_cols = checked_prod(op, {C_in, Hc, Wc});
    need(op, xp_cols <= std::numeric_limits<int>::max(), "padded X columns overflow");
    Tensor Xp = Tensor::empty_on(X.device, N, static_cast<int>(xp_cols), X.dtype);
    pad2d_forward(X, N, C_in, H, W, 0, Hc - H, 0, Wc - W, 0, Xp);
    conv2d_backward_weight(dY, Xp, N, C_out, g.Ho, g.Wo, C_in, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                           groups, dWt);
}

void fill_vtable_conv(detail::OpsVTable& v) {
    fill(v.conv2d_forward, &conv2d_forward);
    fill(v.conv2d_backward_input, &conv2d_backward_input);
    fill(v.conv2d_backward_bias, &conv2d_backward_bias);
    fill(v.conv3d_forward, &conv3d_forward);
    fill(v.conv_transpose2d_forward, &conv_transpose2d_forward);
    fill(v.conv_transpose2d_backward_bias, &conv_transpose2d_backward_bias);
    fill(v.conv_transpose2d_backward_input, &conv_transpose2d_backward_input);
    fill(v.conv_transpose2d_backward_weight, &conv_transpose2d_backward_weight);
}

}  // namespace brotensor::gpu
