// Audio and codec ops on every GPU backend (brosoundml): the 1D convolution
// family (conv_transpose1d and its three backwards, causal_conv1d_update,
// pad1d), Snake / SnakeBeta, the NSF sine source, resample1d and the codec
// quantisers (VQ, FSQ). Contracts follow the CPU backend (src/cpu/conv1d.cpp,
// vocoder_activations.cpp, resample1d.cpp, codec_quant.cpp): signals in FP32 /
// FP16 / BF16, the per-channel Snake parameters and their gradients FP32, VQ
// and FSQ FP32.
//
// conv_transpose1d is cols (C_out kL, L) = Wt_g^T X_g per image and group
// through gpu::gemm, then each output sample gathers its kL / stride column
// products (AU_COL2IM); grouped or narrow convolutions take one direct gather
// (AU_CONVT_FWD) instead. Its input gradient is a strided, dilated, grouped
// conv1d of dY with the same weights through gpu::conv2d.
// Kernels: src/kernels/mir_audio.cpp.

#include "common.h"
#include "conv.h"
#include "ops.h"
#include "../kernels/mir_audio.h"

#include <algorithm>
#include <initializer_list>
#include <vector>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::int32_t i32(long long v) { return static_cast<std::int32_t>(v); }

const void* off(const void* p, std::uint64_t bytes) { return static_cast<const char*>(p) + bytes; }
void* off(void* p, std::uint64_t bytes) { return static_cast<char*>(p) + bytes; }

// One AU_* kernel over items threads, or one workgroup an item (per_group).
void run_audio(const char* op, Device dev, std::uint32_t code, Dtype dt, std::uint8_t flags, std::uint64_t items,
               bool per_group, std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
               std::initializer_list<float> flts = {}) {
    if (items == 0) return;
    const std::uint32_t gx = per_group
        ? static_cast<std::uint32_t>(std::min<std::uint64_t>(items, 65535))
        : kernels::groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kAudioBlock);
    launch_args(launch_1d(op, dev, MirKey{MirKind::Audio, code, dt, dt, 1, dt, flags}, gx), ptrs, ints, flts);
}

int convt1d_out_len(int L, int stride, int padding, int output_padding, int dilation, int kL) {
    return (L - 1) * stride - 2 * padding + dilation * (kL - 1) + output_padding + 1;
}

void check_convt1d(const char* op, int C_in, int C_out, int kL, int stride, int padding, int output_padding,
                   int dilation, int groups) {
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >=1 and divide both C_in and C_out");
    need(op, kL >= 1 && stride >= 1 && dilation >= 1 && padding >= 0 && output_padding >= 0,
         "kL/stride/dilation must be >=1 and padding/output_padding >=0");
    need(op, output_padding < stride || output_padding < dilation, "output_padding must be < stride or < dilation");
}

// ─── conv_transpose1d ───────────────────────────────────────────────────────

// cols is in the signal's dtype, FP32 for BF16 (rounding each product to BF16
// before the overlap-add cost a few BF16 ulp); images go in batches that keep
// it under 256 MiB.
void conv_transpose1d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int L,
                              int C_out, int kL, int stride, int padding, int output_padding, int dilation, int groups,
                              Tensor& Y) {
    const char* op = "conv_transpose1d_forward";
    check_convt1d(op, C_in, C_out, kL, stride, padding, output_padding, dilation, groups);
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, Wt.dtype == dt && (!bias || bias->dtype == dt), "Wt and bias must share X's dtype");
    need(op, Wt.rows == C_in && Wt.cols == C_out / groups * kL, "Wt shape must be (C_in, (C_out/groups)*kL)");
    need(op, !bias || (bias->rows == C_out && bias->cols == 1), "bias shape must be (C_out, 1)");
    need(op, N >= 0 && L >= 1, "N must be >= 0 and L >= 1");
    need(op, X.size() >= static_cast<long long>(N) * C_in * L, "X is smaller than N*C_in*L");
    const int L_out = convt1d_out_len(L, stride, padding, output_padding, dilation, kL);
    need(op, L_out > 0, "non-positive output length");
    Y.device = X.device;
    ensure(Y, N, C_out * L_out, dt);
    if (N == 0) return;
    const Device dev = X.device;
    const int Cgi = C_in / groups, Cgo = C_out / groups, M = Cgo * kL;
    // Grouped or narrow: one direct gather launch instead of a GEMM per
    // group, which makes a depthwise upsample all dispatches.
    if (groups > 1 || Cgi <= 16) {
        run_audio(op, dev, AU_CONVT_FWD, dt, static_cast<std::uint8_t>(bias ? 1u : 0u),
                  std::uint64_t(N) * C_out * L_out, false, {X.data, Wt.data, data(bias), Y.data},
                  {i32(N), i32(C_in), i32(L), i32(C_out), i32(kL), i32(stride), i32(padding), i32(dilation), i32(Cgi),
                   i32(Cgo), i32(L_out)});
        return;
    }
    const std::uint64_t es = dtype_size_bytes(dt);
    const Dtype cdt = dt == Dtype::BF16 ? Dtype::FP32 : dt;
    const std::uint64_t ces = dtype_size_bytes(cdt);
    const std::uint64_t per_image = std::uint64_t(C_out) * kL * L;
    const int nb = static_cast<int>(
        std::max<std::uint64_t>(1, std::min<std::uint64_t>(N, (256ull << 20) / (per_image * ces))));
    Tensor cols = Tensor::empty_on(dev, nb, static_cast<int>(per_image), cdt);
    for (int n0 = 0; n0 < N; n0 += nb) {
        const int nn = std::min(nb, N - n0);
        for (int g = 0; g < groups; ++g) {
            Gemm gm;
            gm.op = op;
            gm.dev = dev;
            gm.da = gm.db = dt;
            gm.dc = cdt;
            gm.a = off(Wt.data, std::uint64_t(g) * Cgi * M * es);
            gm.ta = true;
            gm.lda = M;
            gm.b = off(X.data, (std::uint64_t(n0) * C_in + std::uint64_t(g) * Cgi) * L * es);
            gm.nb = true;
            gm.ldb = L;
            gm.c = off(cols.data, std::uint64_t(g) * M * L * ces);
            gm.ldc = L;
            gm.m = M;
            gm.n = L;
            gm.k = Cgi;
            gm.batch = nn;
            gm.sb = static_cast<long long>(C_in) * L;
            gm.sc = static_cast<long long>(per_image);
            gemm(gm);
        }
        const std::uint8_t flags = static_cast<std::uint8_t>((bias ? 1u : 0u) | (cdt != dt ? 0x10u : 0u));
        run_audio(op, dev, AU_COL2IM, dt, flags, std::uint64_t(nn) * C_out * L_out, false,
                  {cols.data, data(bias), off(Y.data, std::uint64_t(n0) * C_out * L_out * es)},
                  {i32(nn), i32(C_out), i32(L), i32(kL), i32(stride), i32(padding), i32(dilation), i32(Cgo),
                   i32(L_out)});
    }
}

// dX[c_in, l] = sum over (oc, k) of dY[oc, l s - p + k d] W[c_in, oc, k]: a
// conv1d of dY (C_out channels) with W read as OIHW (C_in, C_out / groups, 1,
// kL). Its natural length (L_out + 2p - d (kL - 1) - 1) / s + 1 is L, or more
// when output_padding >= stride; then the first L columns are kept.
void conv_transpose1d_backward_input(const Tensor& Wt, const Tensor& dY, int N, int C_in, int L, int C_out, int kL,
                                     int stride, int padding, int output_padding, int dilation, int groups,
                                     Tensor& dX) {
    const char* op = "conv_transpose1d_backward_input";
    check_convt1d(op, C_in, C_out, kL, stride, padding, output_padding, dilation, groups);
    require_fp(dY.dtype, op);
    need(op, Wt.dtype == dY.dtype, "Wt dtype must match dY");
    const int L_out = convt1d_out_len(L, stride, padding, output_padding, dilation, kL);
    need(op, L_out > 0, "non-positive output length");
    need(op, Wt.rows == C_in && Wt.cols == C_out / groups * kL, "Wt shape must be (C_in, (C_out/groups)*kL)");
    need(op, dY.rows == N && dY.cols == C_out * L_out, "dY shape must be (N, C_out*L_out)");
    dX.device = dY.device;
    ensure(dX, N, C_in * L, dY.dtype);
    if (N == 0 || C_in * L == 0) return;
    const int Lc = (L_out + 2 * padding - dilation * (kL - 1) - 1) / stride + 1;
    Conv2d a;
    a.op = op;
    a.dev = dY.device;
    a.dt = dY.dtype;
    a.n = N; a.cin = C_out; a.h = 1; a.wd = L_out; a.cout = C_in; a.kh = 1; a.kw = kL;
    a.sh = 1; a.sw = stride; a.ph = 0; a.pw = padding; a.dh = 1; a.dw = dilation; a.groups = groups;
    a.x = dY.data;
    a.w = Wt.data;
    if (Lc == L) {
        a.y = dX.data;
        conv2d(a);
        return;
    }
    Tensor t = Tensor::empty_on(dY.device, N, C_in * Lc, dY.dtype);
    a.y = t.data;
    conv2d(a);
    gpu::copy_d2d_strided(t, 0, Lc, dX, 0, L, L, N * C_in);
}

void conv_transpose1d_backward_weight(const Tensor& X, const Tensor& dY, int N, int C_in, int L, int C_out, int kL,
                                      int stride, int padding, int output_padding, int dilation, int groups,
                                      Tensor& dWt) {
    const char* op = "conv_transpose1d_backward_weight";
    check_convt1d(op, C_in, C_out, kL, stride, padding, output_padding, dilation, groups);
    require_fp(X.dtype, op);
    need(op, dY.dtype == X.dtype && dWt.dtype == X.dtype, "X, dY and dWt must share one dtype");
    const int L_out = convt1d_out_len(L, stride, padding, output_padding, dilation, kL);
    need(op, L_out > 0, "non-positive output length");
    const int Cg_out = C_out / groups;
    need(op, dWt.rows == C_in && dWt.cols == Cg_out * kL, "dWt shape must be (C_in, (C_out/groups)*kL)");
    need(op, X.rows == N && X.cols == C_in * L, "X shape must be (N, C_in*L)");
    need(op, dY.rows == N && dY.cols == C_out * L_out, "dY shape must be (N, C_out*L_out)");
    if (C_in == 0 || Cg_out == 0 || N == 0) return;
    run_audio(op, X.device, AU_CONVT_BWD_W, X.dtype, 0, std::uint64_t(C_in) * Cg_out * kL, true,
              {X.data, dY.data, dWt.data},
              {i32(N), i32(C_in), i32(L), i32(C_out), i32(kL), i32(stride), i32(padding), i32(dilation),
               i32(C_in / groups), i32(Cg_out), i32(L_out)});
}

void conv_transpose1d_backward_bias(const Tensor& dY, int N, int C_out, int L_out, Tensor& dB) {
    const char* op = "conv_transpose1d_backward_bias";
    need(op, dB.rows == C_out && dB.cols == 1 && dB.dtype == dY.dtype, "dB shape must be (C_out, 1) of dY's dtype");
    need(op, dY.rows == N && dY.cols == static_cast<long long>(C_out) * L_out, "dY shape must be (N, C_out*L_out)");
    gpu::conv2d_backward_bias(dY, N, C_out, 1, L_out, dB);  // dB += per-channel sums
}

void causal_conv1d_update(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C, int L_step, int kL,
                          int dilation, Tensor& state, Tensor& Y) {
    const char* op = "causal_conv1d_update";
    require_fp(X.dtype, op);
    for (const Tensor* t : std::initializer_list<const Tensor*>{&Wt, bias, &state}) {
        need(op, !t || t->dtype == X.dtype, "all operands must share X's dtype");
    }
    need(op, kL >= 1 && dilation >= 1 && L_step >= 1 && N >= 0 && C >= 1, "kL/dilation/L_step/C must be >=1 and N >=0");
    need(op, Wt.rows == C && Wt.cols == kL, "Wt shape must be (C, kL) — one depthwise filter per channel");
    need(op, !bias || (bias->rows == C && bias->cols == 1), "bias shape must be (C, 1)");
    const int hist = (kL - 1) * dilation;
    need(op, state.rows == N && state.cols == C * hist, "state shape must be (N, C*(kL-1)*dilation)");
    need(op, X.size() >= static_cast<long long>(N) * C * L_step, "X is smaller than N*C*L_step");
    Y.device = X.device;
    ensure(Y, N, C * L_step, X.dtype);
    if (N == 0) return;
    if (L_step == 1) {
        run_audio(op, X.device, AU_CAUSAL, X.dtype, static_cast<std::uint8_t>(bias ? 1u : 0u), std::uint64_t(N) * C,
                  false, {X.data, Wt.data, data(bias), state.data, Y.data},
                  {i32(C), i32(L_step), i32(kL), i32(dilation), i32(N * C)});
        return;
    }
    const long long total = static_cast<long long>(N) * C * L_step;
    need(op, total <= 0x7fffffffLL, "N*C*L_step exceeds 32-bit element index");
    run_audio(op, X.device, AU_CAUSAL_SEQ, X.dtype, static_cast<std::uint8_t>(bias ? 1u : 0u),
              static_cast<std::uint64_t>(total), false, {X.data, Wt.data, data(bias), state.data, Y.data},
              {i32(C), i32(L_step), i32(kL), i32(dilation), i32(total)});
    if (hist > 0) {
        const long long st_total = static_cast<long long>(N) * C * hist;
        need(op, st_total <= 0x7fffffffLL, "state exceeds 32-bit element index");
        Tensor prev;
        const void* old_s = state.data;
        if (L_step < hist) {
            prev = state.clone();
            old_s = prev.data;
        }
        run_audio(op, X.device, AU_CAUSAL_STATE, X.dtype, 0u, static_cast<std::uint64_t>(st_total), false,
                  {X.data, old_s, state.data}, {i32(L_step), i32(hist), i32(st_total)});
    }
}

void check_pad(const char* op, int N, int C, int L, int pad_left, int pad_right, int mode) {
    need(op, N >= 0 && C >= 1 && L >= 1, "C/L must be >=1 and N >=0");
    need(op, pad_left >= 0 && pad_right >= 0, "pad counts must be >=0");
    need(op, mode >= 0 && mode <= 2, "mode must be 0 (zero), 1 (reflect) or 2 (replicate)");
    need(op, mode != 1 || (pad_left < L && pad_right < L), "reflect padding requires pad_left and pad_right < L");
}

void pad1d(const char* op, std::uint32_t code, const Tensor& src, int N, int C, int L, int pad_left, int pad_right,
           int mode, Tensor& dst) {
    const int L_pad = L + pad_left + pad_right;
    run_audio(op, src.device, code, src.dtype, static_cast<std::uint8_t>(mode),
              std::uint64_t(N) * C * (code == AU_PAD ? L_pad : L), false, {src.data, dst.data},
              {i32(L), i32(pad_left), i32(L_pad), i32(N * C)});
}

void pad1d_forward(const Tensor& X, int N, int C, int L, int pad_left, int pad_right, int mode, Tensor& Y) {
    const char* op = "pad1d_forward";
    require_fp(X.dtype, op);
    check_pad(op, N, C, L, pad_left, pad_right, mode);
    need(op, X.rows == N && X.cols == C * L, "X shape must be (N, C*L)");
    Y.device = X.device;
    ensure(Y, N, C * (L + pad_left + pad_right), X.dtype);
    if (N == 0) return;
    pad1d(op, AU_PAD, X, N, C, L, pad_left, pad_right, mode, Y);
}

void pad1d_backward(const Tensor& dY, int N, int C, int L, int pad_left, int pad_right, int mode, Tensor& dX) {
    const char* op = "pad1d_backward";
    require_fp(dY.dtype, op);
    check_pad(op, N, C, L, pad_left, pad_right, mode);
    need(op, dY.rows == N && dY.cols == C * (L + pad_left + pad_right),
         "dY shape must be (N, C*(L+pad_left+pad_right))");
    dX.device = dY.device;
    ensure(dX, N, C * L, dY.dtype);
    if (N == 0) return;
    pad1d(op, AU_PAD_BWD, dY, N, C, L, pad_left, pad_right, mode, dX);
}

// ─── Snake and the sine source ──────────────────────────────────────────────

void check_snake(const char* op, const Tensor& X, const Tensor& alpha, const Tensor* beta, int N, int C, int L) {
    require_fp(X.dtype, op);
    need(op, N >= 0 && C >= 0 && L >= 0, "N, C, L must be non-negative");
    need(op, X.rows == N && X.cols == static_cast<long long>(C) * L, "X must be shaped (N, C*L)");
    need(op, alpha.dtype == Dtype::FP32 && alpha.size() == C, "alpha must have C FP32 elements");
    need(op, !beta || (beta->dtype == Dtype::FP32 && beta->size() == C), "beta must have C FP32 elements");
}

// The cycle prefix (one thread), then a thread a sample.
void sine_source_forward(const Tensor& f0, const Tensor& phase0, const Tensor& w, const Tensor& b, int upsample,
                         float sample_rate, float sine_amp, float noise_std, float uv_std, std::uint64_t key,
                         Tensor& Y) {
    const char* op = "sine_source_forward";
    const int F = f0.cols;
    Tensor cyc = Tensor::empty_on(f0.device, 1, F, Dtype::FP32);
    const std::initializer_list<const void*> ptrs = {f0.data, cyc.data, phase0.data, w.data, b.data, Y.data};
    const std::initializer_list<std::int32_t> ints = {F, upsample, w.cols, static_cast<std::int32_t>(key),
                                                      static_cast<std::int32_t>(key >> 32)};
    const std::initializer_list<float> flts = {sample_rate, sine_amp, noise_std, uv_std};
    const MirKey cyc_k{MirKind::Audio, AU_SINE_CYC, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, 0};
    launch_args(launch_1d(op, f0.device, cyc_k, 1u), ptrs, ints, flts);
    const MirKey src_k{MirKind::Audio, AU_SINE_SRC, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, 0};
    launch_args(launch_1d(op, f0.device, src_k,
                          kernels::groups_1d(static_cast<std::uint32_t>(Y.cols), 1, kernels::kAudioBlock)),
                ptrs, ints, flts);
}

void snake_forward(const Tensor& X, const Tensor& alpha, const Tensor* beta, int N, int C, int L, Tensor& Y) {
    const char* op = "snake_forward";
    check_snake(op, X, alpha, beta, N, C, L);
    Y.device = X.device;
    ensure(Y, N, C * L, X.dtype);  // Y may be X (in place)
    if (N == 0 || C * L == 0) return;
    const std::uint32_t total = static_cast<std::uint32_t>(static_cast<long long>(N) * C * L);
    run_audio(op, X.device, AU_SNAKE, X.dtype, static_cast<std::uint8_t>(beta ? 1u : 0u), total, false,
              {X.data, alpha.data, data(beta), Y.data}, {i32(C), i32(L), static_cast<std::int32_t>(total)});
}

void snake_backward(const Tensor& X, const Tensor& alpha, const Tensor* beta, const Tensor& dY, int N, int C, int L,
                    Tensor& dX, Tensor& dAlpha, Tensor* dBeta) {
    const char* op = "snake_backward";
    check_snake(op, X, alpha, beta, N, C, L);
    need(op, (beta == nullptr) == (dBeta == nullptr), "dBeta must be non-null exactly when beta is non-null");
    need(op, dY.dtype == X.dtype && dY.rows == N && dY.cols == static_cast<long long>(C) * L,
         "dY must be shaped (N, C*L) in X's dtype");
    need(op, dAlpha.rows == C && dAlpha.cols == 1 && dAlpha.dtype == Dtype::FP32, "dAlpha must be (C, 1) FP32");
    need(op, !dBeta || (dBeta->rows == C && dBeta->cols == 1 && dBeta->dtype == Dtype::FP32),
         "dBeta must be (C, 1) FP32");
    dX.device = X.device;
    ensure(dX, N, C * L, X.dtype);
    if (N == 0 || C * L == 0) return;
    run_audio(op, X.device, AU_SNAKE_BWD, X.dtype, static_cast<std::uint8_t>(beta ? 1u : 0u),
              static_cast<std::uint64_t>(C), true,
              {X.data, alpha.data, data(beta), dY.data, dX.data, dAlpha.data, data(dBeta)},
              {i32(C), i32(L), i32(N)});
}

// ─── resample1d ─────────────────────────────────────────────────────────────

void check_resample(const char* op, int N, int C, int L_in, int L_out, int mode) {
    need(op, N >= 0 && C >= 0 && L_in >= 0 && L_out >= 0, "N, C, L_in, L_out must be non-negative");
    need(op, mode == 0 || mode == 1, "mode must be 0 (nearest) or 1 (linear)");
    need(op, !(L_out > 0 && L_in == 0), "L_in must be > 0 when L_out > 0");
}

void resample1d_forward(const Tensor& X, int N, int C, int L_in, int L_out, int mode, Tensor& Y) {
    const char* op = "resample1d_forward";
    require_fp(X.dtype, op);
    check_resample(op, N, C, L_in, L_out, mode);
    need(op, X.size() >= static_cast<long long>(N) * C * L_in, "X is smaller than N*C*L_in");
    Y.device = X.device;
    ensure(Y, N, C * L_out, X.dtype);
    if (N == 0 || C * L_out == 0) return;
    run_audio(op, X.device, AU_RESAMPLE, X.dtype, static_cast<std::uint8_t>(mode), std::uint64_t(N) * C * L_out,
              false, {X.data, Y.data}, {i32(L_in), i32(L_out), i32(N * C)});
}

void resample1d_backward(const Tensor& dY, int N, int C, int L_in, int L_out, int mode, Tensor& dX) {
    const char* op = "resample1d_backward";
    require_fp(dY.dtype, op);
    check_resample(op, N, C, L_in, L_out, mode);
    need(op, dY.size() >= static_cast<long long>(N) * C * L_out, "dY is smaller than N*C*L_out");
    dX.device = dY.device;
    ensure(dX, N, C * L_in, dY.dtype);
    if (N == 0 || C * L_in == 0) return;
    if (L_out == 0) {
        dX.zero();
        return;
    }
    run_audio(op, dY.device, AU_RESAMPLE_BWD, dY.dtype, static_cast<std::uint8_t>(mode), std::uint64_t(N) * C * L_in,
              false, {dY.data, dX.data}, {i32(L_in), i32(L_out), i32(N * C)});
}

// ─── codec quantisers ───────────────────────────────────────────────────────

void vq_encode_forward(const Tensor& x, const Tensor& codebook, Tensor& indices, Tensor& quantized) {
    const char* op = "vq_encode_forward";
    need(op, x.dtype == Dtype::FP32 && codebook.dtype == Dtype::FP32, "x and codebook must be FP32");
    const int N = x.rows, D = x.cols, K = codebook.rows;
    need(op, codebook.cols == D, "codebook must have the same column count as x");
    need(op, !(K == 0 && N != 0), "codebook must have at least one codeword");
    indices.device = quantized.device = x.device;
    ensure(indices, N, 1, Dtype::INT32);
    ensure(quantized, N, D, Dtype::FP32);
    if (N == 0) return;
    run_audio(op, x.device, AU_VQ, Dtype::FP32, 0, static_cast<std::uint64_t>(N), true,
              {x.data, codebook.data, quantized.data, indices.data}, {i32(N), i32(D), i32(K)});
}

void fsq_quantize_forward(const Tensor& x, const Tensor& levels, Tensor& quantized, Tensor& packed_indices) {
    const char* op = "fsq_quantize_forward";
    need(op, x.dtype == Dtype::FP32, "x must be FP32");
    need(op, levels.dtype == Dtype::INT32, "levels must be INT32");
    const int N = x.rows, D = x.cols;
    need(op, levels.size() == D, "levels must have D elements (one per column of x)");
    // Every level count must be >= 2; the levels are device data, read once.
    std::vector<std::int32_t> lv(static_cast<std::size_t>(D));
    if (D > 0) levels.copy_to_host_raw(lv.data(), lv.size() * sizeof(std::int32_t));
    for (std::int32_t l : lv) need(op, l >= 2, "every level count must be >= 2");
    quantized.device = packed_indices.device = x.device;
    ensure(quantized, N, D, Dtype::FP32);
    ensure(packed_indices, N, 1, Dtype::INT32);
    if (N == 0 || D == 0) return;
    run_audio(op, x.device, AU_FSQ, Dtype::FP32, 0, static_cast<std::uint64_t>(N), false,
              {x.data, levels.data, quantized.data, packed_indices.data}, {i32(N), i32(D)});
}

// The straight-through backwards: dX = dQuantized.
void straight_through(const char* op, const Tensor& dQ, Tensor& dX) {
    need(op, dQ.dtype == Dtype::FP32, "dQuantized must be FP32");
    dX.device = dQ.device;
    ensure(dX, dQ.rows, dQ.cols, Dtype::FP32);
    if (dQ.size() == 0 || dX.data == dQ.data) return;
    gpu::copy_d2d(dQ, 0, dX, 0, static_cast<int>(dQ.size()));
}

void vq_encode_backward(const Tensor& dQ, Tensor& dX) { straight_through("vq_encode_backward", dQ, dX); }
void fsq_quantize_backward(const Tensor& dQ, Tensor& dX) { straight_through("fsq_quantize_backward", dQ, dX); }

}  // namespace

void audio_pad1d(const Tensor& X, int rows, int L, int pad_left, int pad_right, int mode, Tensor& Y) {
    pad1d("stft", AU_PAD, X, rows, 1, L, pad_left, pad_right, mode, Y);
}

void fill_vtable_audio(detail::OpsVTable& v) {
    fill(v.conv_transpose1d_forward, &conv_transpose1d_forward);
    fill(v.conv_transpose1d_backward_input, &conv_transpose1d_backward_input);
    fill(v.conv_transpose1d_backward_weight, &conv_transpose1d_backward_weight);
    fill(v.conv_transpose1d_backward_bias, &conv_transpose1d_backward_bias);
    fill(v.causal_conv1d_update, &causal_conv1d_update);
    fill(v.pad1d_forward, &pad1d_forward);
    fill(v.pad1d_backward, &pad1d_backward);
    fill(v.snake_forward, &snake_forward);
    fill(v.sine_source_forward, &sine_source_forward);
    fill(v.snake_backward, &snake_backward);
    fill(v.resample1d_forward, &resample1d_forward);
    fill(v.resample1d_backward, &resample1d_backward);
    fill(v.vq_encode_forward, &vq_encode_forward);
    fill(v.vq_encode_backward, &vq_encode_backward);
    fill(v.fsq_quantize_forward, &fsq_quantize_forward);
    fill(v.fsq_quantize_backward, &fsq_quantize_backward);
}

}  // namespace brotensor::gpu
