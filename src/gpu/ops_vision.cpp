// Vision-model convolutions on every GPU backend: torchvision's modulated
// deformable convolution (BiRefNet), StyleGAN3's modulated_conv2d, the
// convolution weight gradient through im2col, and conv_transpose2d as a GEMM
// plus overlap-add. Every operand in X's dtype (FP32 / FP16 / BF16), FP32
// accumulation, outputs resized and overwritten.
//
// * deform_conv2d: per image, group and slab of output pixels, a bilinear
//   im2col (MI_DEFORM_COL) and the GEMM W_g col; bias by channel.
// * modulated_conv2d: the per-sample weights and demodulation coefficients in
//   one pass (MI_MODW), then one grouped conv2d with groups = N over the batch
//   seen as a single N * C_in channel image.
// * conv2d_backward_weight and modulated_conv2d_backward: im2col slabs
//   (MI_DEFORM_COL without offsets) and dW += dY col^T through gpu::gemm; the
//   demodulation's chain rule, ds and dW in MI_MODW_*; dX is
//   conv2d_backward_input with w''.
// * conv_transpose2d: cols (C_out kH kW, H W) = Wt_g^T X_g per image and group
//   through gpu::gemm, then the 2D overlap-add gather (MI_COL2IM2D).
// Kernels: src/kernels/mir_vision.cpp.

#include "common.h"
#include "conv.h"
#include "ops.h"
#include "../kernels/mir_vision.h"

#include <algorithm>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::int32_t i32(long long v) { return static_cast<std::int32_t>(v); }
std::int32_t pack16(int lo, int hi) {
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16));
}
std::size_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }

const void* opt(const Tensor* t) { return t && t->data && t->size() > 0 ? t->data : nullptr; }

const char* at(const void* p, std::size_t bytes) { return static_cast<const char*>(p) + bytes; }
char* at(void* p, std::size_t bytes) { return static_cast<char*>(p) + bytes; }

void run_vision(const char* op, Device dev, std::uint32_t code, Dtype dt, std::uint8_t flags, std::uint64_t items,
                bool per_group, std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
                std::initializer_list<float> flts = {}) {
    if (items == 0) return;
    const std::uint32_t gx = per_group ? static_cast<std::uint32_t>(std::min<std::uint64_t>(items, 65535))
                                       : kernels::groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kVisionBlock);
    launch_args(launch_1d(op, dev, MirKey{MirKind::Vision, code, dt, dt, 1, dt, flags}, gx), ptrs, ints, flts);
}

// col (Cgi kH kW, np) of image `x` (C_in, H, W), input channels from
// ic_base, output pixels [p0, p0 + np): MI_DEFORM_COL without offsets.
void im2col(const char* op, Device dev, Dtype dt, const void* x, void* col, int Cgi, int H, int W, int Ho, int Wo,
            int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw, int ic_base, int p0, int np) {
    run_vision(op, dev, MI_DEFORM_COL, dt, 0, std::uint64_t(Cgi) * kH * kW * np, false, {x, nullptr, nullptr, col},
               {i32(Cgi), i32(H), i32(W), i32(Wo), i32(static_cast<long long>(Ho) * Wo), i32(kH), i32(kW),
                pack16(sh, sw), pack16(ph, pw), pack16(dh, dw), 1, i32(ic_base), i32(p0), i32(np)});
}

// Pixel slab for a col of `rows` rows: <= 32 Mi elements, a multiple of 64.
int slab(long long rows, int P) {
    long long pcn = std::max<long long>(1, (32ll << 20) / std::max<long long>(rows, 1));
    if (pcn < P) pcn = std::max<long long>(64, pcn / 64 * 64);
    return static_cast<int>(std::min<long long>(pcn, P));
}

// dW_g (Cgo, Kd) (+)= dY_g (Cgo, P) col^T over every image, pixel slab by
// slab: dW in `dc` (row pitch Kd), dY / col in `dt`. A pointwise convolution
// needs no im2col: col is the image itself.
void weight_grad(const char* op, Device dev, Dtype dt, Dtype dc, const void* x, const void* dy, void* dw, int n_img,
                 std::size_t x_img, std::size_t dy_img, std::size_t dw_img, int C_in, int H, int W, int C_out, int kH,
                 int kW, int sh, int sw, int ph, int pw, int dh, int dwl, int groups, bool accumulate) {
    const int Ho = (H + 2 * ph - dh * (kH - 1) - 1) / sh + 1, Wo = (W + 2 * pw - dwl * (kW - 1) - 1) / sw + 1;
    const int P = Ho * Wo, Cgi = C_in / groups, Cgo = C_out / groups;
    const long long Kd = static_cast<long long>(Cgi) * kH * kW;
    const std::size_t es = esize(dt), ces = esize(dc);
    const bool pw1 = kH == 1 && kW == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0;
    const int np_max = pw1 ? P : slab(Kd, P);
    Tensor col;
    if (!pw1) col = Tensor::empty_on(dev, static_cast<int>(Kd), np_max, dt);
    for (int n = 0; n < n_img; ++n) {
        for (int g = 0; g < groups; ++g) {
            for (int p0 = 0; p0 < P; p0 += np_max) {
                const int np = std::min(np_max, P - p0);
                Gemm gm;
                gm.op = op;
                gm.dev = dev;
                gm.a = at(dy, n * dy_img + (std::size_t(g) * Cgo * P + p0) * es);
                gm.lda = P;
                if (pw1) {
                    // B (n = Cgi, k = P): the image's channel rows.
                    gm.b = at(x, n * x_img + std::size_t(g) * Cgi * P * es);
                    gm.ldb = P;
                } else {
                    im2col(op, dev, dt, at(x, n * x_img), col.data, Cgi, H, W, Ho, Wo, kH, kW, sh, sw, ph, pw, dh,
                           dwl, g * Cgi, p0, np);
                    gm.b = col.data;
                    gm.ldb = np;
                }
                gm.c = at(dw, n * dw_img + std::size_t(g) * Cgo * Kd * ces);
                gm.ldc = static_cast<int>(Kd);
                gm.da = gm.db = dt;
                gm.dc = dc;
                gm.m = Cgo; gm.n = static_cast<int>(Kd); gm.k = np;
                gm.epi = (accumulate || p0 > 0) ? EPI_ACCUM : EPI_STORE;
                gemm(gm);
            }
        }
    }
}

}  // namespace

// ─── deformable convolution ────────────────────────────────────────────────

void deform_conv2d_forward(const Tensor& X, const Tensor& offset, const Tensor* mask, const Tensor& Wt,
                           const Tensor* bias, int N, int C_in, int H, int W, int C_out, int kH, int kW, int stride_h,
                           int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups, int deform_groups,
                           Tensor& Y) {
    const char* op = "deform_conv2d_forward";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, Wt.dtype == dt && offset.dtype == dt && (!opt(mask) || mask->dtype == dt) && (!opt(bias) || bias->dtype == dt),
         "X, offset, mask, Wt, bias dtype must match");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0, "groups must divide C_in and C_out");
    need(op, deform_groups >= 1 && C_in % deform_groups == 0, "deform_groups must divide C_in");
    need(op, N >= 0 && H > 0 && W > 0 && kH > 0 && kW > 0 && stride_h > 0 && stride_w > 0 && dil_h > 0 && dil_w > 0 &&
                 pad_h >= 0 && pad_w >= 0,
         "bad geometry");
    need(op, stride_h < 65536 && stride_w < 65536 && pad_h < 65536 && pad_w < 65536 && dil_h < 65536 && dil_w < 65536,
         "geometry above 65535");
    const int Ho = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    const int Wo = (W + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    const int Cgi = C_in / groups, Cgo = C_out / groups, kk = kH * kW, P = Ho * Wo;
    const long long Kd = static_cast<long long>(Cgi) * kk;
    need(op, X.size() >= static_cast<long long>(N) * C_in * H * W, "X is smaller than N*C_in*H*W");
    need(op, Wt.size() == C_out * Kd, "Wt must be (C_out, C_in/groups*kH*kW)");
    need(op, offset.size() >= static_cast<long long>(N) * deform_groups * 2 * kk * P, "offset is too small");
    need(op, !opt(mask) || mask->size() >= static_cast<long long>(N) * deform_groups * kk * P, "mask is too small");
    need(op, !opt(bias) || bias->size() == C_out, "bias must have C_out elements");
    const long long out_cols = static_cast<long long>(C_out) * P;
    need(op, out_cols <= 0x7fffffffLL, "output too large");
    if (Y.data == nullptr) Y.device = X.device;
    ensure(Y, N, static_cast<int>(out_cols), dt);
    if (N == 0) return;

    const Device dev = X.device;
    const std::size_t es = esize(dt);
    const int pcn = slab(Kd, P);
    Tensor col = Tensor::empty_on(dev, static_cast<int>(Kd), pcn, dt);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            for (int p0 = 0; p0 < P; p0 += pcn) {
                const int np = std::min(pcn, P - p0);
                const void* off_p = at(offset.data, std::size_t(n) * deform_groups * 2 * kk * P * es);
                const void* mask_p = opt(mask) ? at(mask->data, std::size_t(n) * deform_groups * kk * P * es) : nullptr;
                const std::uint8_t flags = static_cast<std::uint8_t>(1u | (mask_p ? 2u : 0u));
                run_vision(op, dev, MI_DEFORM_COL, dt, flags, std::uint64_t(Kd) * np, false,
                           {at(X.data, std::size_t(n) * C_in * H * W * es), off_p, mask_p, col.data},
                           {i32(Cgi), i32(H), i32(W), i32(Wo), i32(P), i32(kH), i32(kW), pack16(stride_h, stride_w),
                            pack16(pad_h, pad_w), pack16(dil_h, dil_w), i32(C_in / deform_groups), i32(g * Cgi),
                            i32(p0), i32(np)});
                Gemm gm;
                gm.op = op;
                gm.dev = dev;
                gm.a = at(Wt.data, std::size_t(g) * Cgo * Kd * es);
                gm.b = col.data;
                gm.c = at(Y.data, ((std::size_t(n) * C_out + std::size_t(g) * Cgo) * P + p0) * es);
                gm.da = gm.db = gm.dc = dt;
                gm.m = Cgo; gm.n = np; gm.k = static_cast<int>(Kd);
                gm.lda = static_cast<int>(Kd); gm.ldb = np; gm.ldc = P;
                gm.nb = true;
                gemm(gm);
            }
        }
    }
    if (opt(bias)) {
        for (int n = 0; n < N; ++n) {
            Tensor yn = Tensor::view(Y.device, at(Y.data, std::size_t(n) * out_cols * es), 1,
                                     static_cast<int>(out_cols), dt);
            add_channel_bias_inplace(yn, *bias, C_out, P);
        }
    }
}

// ─── StyleGAN3 modulated convolution ───────────────────────────────────────

void modulated_conv2d_forward(const Tensor& X, const Tensor& W, const Tensor& s, int N, int C_in, int H, int Wd,
                              int C_out, int kH, int kW, int pad_h, int pad_w, bool demodulate, float eps,
                              Tensor& dcoef, Tensor& Y) {
    const char* op = "modulated_conv2d_forward";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, W.dtype == dt && s.dtype == dt, "W/s dtype must match X");
    const long long wk = static_cast<long long>(C_in) * kH * kW;
    need(op, N >= 0 && C_in > 0 && C_out > 0 && kH > 0 && kW > 0 && pad_h >= 0 && pad_w >= 0, "bad dimension");
    need(op, X.rows == N && X.cols == static_cast<long long>(C_in) * H * Wd, "X shape mismatch");
    need(op, W.rows == C_out && W.cols == wk, "W shape mismatch");
    need(op, s.rows == N && s.cols == C_in, "s shape mismatch");
    const int Ho = H + 2 * pad_h - (kH - 1), Wo = Wd + 2 * pad_w - (kW - 1);
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    if (dcoef.data == nullptr) dcoef.device = X.device;
    ensure(dcoef, N, C_out, Dtype::FP32);
    const long long out_cols = static_cast<long long>(C_out) * Ho * Wo;
    need(op, out_cols <= 0x7fffffffLL, "output too large");
    if (Y.data == nullptr) Y.device = X.device;
    ensure(Y, N, static_cast<int>(out_cols), dt);
    if (N == 0) return;
    need(op, N <= 65535, "N above 65535");

    Tensor Wn = Tensor::empty_on(X.device, N * C_out, static_cast<int>(wk), dt);
    run_vision(op, X.device, MI_MODW, dt, static_cast<std::uint8_t>(demodulate ? 1u : 0u), std::uint64_t(N) * C_out,
               true, {W.data, s.data, Wn.data, dcoef.data}, {i32(N), i32(C_out), i32(C_in), i32(kH * kW)}, {eps});
    Conv2d p;
    p.op = op;
    p.dev = X.device;
    p.dt = dt;
    p.x = X.data; p.w = Wn.data; p.y = Y.data;
    p.n = 1; p.cin = N * C_in; p.h = H; p.wd = Wd; p.cout = N * C_out;
    p.kh = kH; p.kw = kW; p.ph = pad_h; p.pw = pad_w;
    p.groups = N;
    conv2d(p);
}

// ─── weight gradients through im2col ───────────────────────────────────────

// dWt (C_out, C_in / groups kH kW) += sum over images of dY_g col_g^T,
// accumulated in dWt's (= X's) dtype one pixel slab at a time.
void conv2d_backward_weight(const Tensor& X, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                            int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                            Tensor& dWt) {
    const char* op = "conv2d_backward_weight";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, dY.dtype == dt && dWt.dtype == dt, "X, dY, dWt dtype must match");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0, "groups must divide C_in and C_out");
    need(op, N >= 0 && H > 0 && W > 0 && kH > 0 && kW > 0 && stride_h > 0 && stride_w > 0 && dil_h > 0 && dil_w > 0 &&
                 pad_h >= 0 && pad_w >= 0 && stride_h < 65536 && stride_w < 65536 && pad_h < 65536 &&
                 pad_w < 65536 && dil_h < 65536 && dil_w < 65536,
         "bad geometry");
    const int Ho = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    const int Wo = (W + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    const long long Kd = static_cast<long long>(C_in / groups) * kH * kW;
    need(op, dWt.size() == C_out * Kd, "dWt shape mismatch");
    need(op, X.size() >= static_cast<long long>(N) * C_in * H * W, "X is smaller than N*C_in*H*W");
    need(op, dY.size() >= static_cast<long long>(N) * C_out * Ho * Wo, "dY is smaller than N*C_out*H_out*W_out");
    if (N == 0) return;
    const std::size_t es = esize(dt);
    // Each image accumulates onto dWt (the contract: the caller zeros).
    weight_grad(op, X.device, dt, dt, X.data, dY.data, dWt.data, N, std::size_t(C_in) * H * W * es,
                std::size_t(C_out) * Ho * Wo * es, 0, C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w,
                dil_h, dil_w, groups, true);
}

// Per sample: dw'' (FP32) from im2col, dw' through the demodulation, ds and
// (when dW is committed) dW from dw', dX through conv2d_backward_input with
// w'' over the batch as one grouped convolution.
void modulated_conv2d_backward(const Tensor& X, const Tensor& W, const Tensor& s, const Tensor& dcoef, const Tensor& dY,
                               int N, int C_in, int H, int Wd, int C_out, int kH, int kW, int pad_h, int pad_w,
                               bool demodulate, float /*eps: the forward's coefficients come in as dcoef*/, Tensor& dX,
                               Tensor& dW, Tensor& ds) {
    const char* op = "modulated_conv2d_backward";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, W.dtype == dt && s.dtype == dt && dY.dtype == dt, "W/s/dY dtype must match X");
    need(op, dcoef.dtype == Dtype::FP32, "dcoef must be FP32");
    const long long wk = static_cast<long long>(C_in) * kH * kW;
    need(op, N >= 0 && C_in > 0 && C_out > 0 && kH > 0 && kW > 0 && pad_h >= 0 && pad_w >= 0 && N <= 65535,
         "bad dimension");
    need(op, W.rows == C_out && W.cols == wk, "W shape mismatch");
    need(op, s.rows == N && s.cols == C_in, "s shape mismatch");
    need(op, dcoef.rows == N && dcoef.cols == C_out, "dcoef must be (N, C_out)");
    const int Ho = H + 2 * pad_h - (kH - 1), Wo = Wd + 2 * pad_w - (kW - 1);
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    need(op, X.size() >= static_cast<long long>(N) * C_in * H * Wd, "X shape mismatch");
    need(op, dY.size() >= static_cast<long long>(N) * C_out * Ho * Wo, "dY shape mismatch");
    const bool want_dW = dW.data != nullptr;
    if (want_dW) need(op, dW.dtype == dt && dW.rows == C_out && dW.cols == wk, "dW must be (C_out, C_in kH kW) in X's dtype");
    const Device dev = X.device;
    if (dX.data == nullptr) dX.device = dev;
    ensure(dX, N, static_cast<int>(static_cast<long long>(C_in) * H * Wd), dt);
    if (ds.data == nullptr) ds.device = dev;
    ensure(ds, N, C_in, dt);
    if (N == 0) return;
    const std::size_t es = esize(dt);
    const std::initializer_list<std::int32_t> mod_ints = {i32(N), i32(C_out), i32(C_in), i32(kH * kW)};

    // w'' from the forward's coefficients, then dX = conv2d_backward_input.
    Tensor Wn = Tensor::empty_on(dev, N * C_out, static_cast<int>(wk), dt);
    run_vision(op, dev, MI_MODW, dt, static_cast<std::uint8_t>((demodulate ? 1u : 0u) | 2u), std::uint64_t(N) * C_out,
               true, {W.data, s.data, Wn.data, dcoef.data}, mod_ints, {0.0f});
    Tensor dXv = Tensor::view(dev, dX.data, 1, static_cast<int>(static_cast<long long>(N) * C_in * H * Wd), dt);
    const Tensor dYv = Tensor::view(dev, dY.data, 1, static_cast<int>(static_cast<long long>(N) * C_out * Ho * Wo), dt);
    conv2d_backward_input(Wn, dYv, 1, N * C_in, H, Wd, N * C_out, kH, kW, 1, 1, pad_h, pad_w, 1, 1, N, dXv);

    // dw'' (N, C_out, wk) FP32: each sample its own weight gradient.
    Tensor dwp = Tensor::empty_on(dev, N * C_out, static_cast<int>(wk), Dtype::FP32);
    weight_grad(op, dev, dt, Dtype::FP32, X.data, dY.data, dwp.data, N, std::size_t(C_in) * H * Wd * es,
                std::size_t(C_out) * Ho * Wo * es, std::size_t(C_out) * wk * 4u, C_in, H, Wd, C_out, kH, kW, 1, 1,
                pad_h, pad_w, 1, 1, 1, false);
    if (demodulate) {   // dw'' -> dw'
        run_vision(op, dev, MI_MODW_BWD, dt, 0, std::uint64_t(N) * C_out, true,
                   {W.data, s.data, dwp.data, dcoef.data}, mod_ints);
    }
    run_vision(op, dev, MI_MODW_DS, dt, 0, std::uint64_t(N) * C_in, false, {W.data, dwp.data, ds.data}, mod_ints);
    if (want_dW) {
        run_vision(op, dev, MI_MODW_DW, dt, 0, std::uint64_t(C_out) * wk, false, {s.data, dwp.data, dW.data}, mod_ints);
    }
}

// ─── conv_transpose2d as GEMM + overlap-add ────────────────────────────────

// Called by conv_transpose2d_forward after its checks, with Y sized. Returns
// false (nothing recorded) when one image's columns would exceed the 256 MiB
// budget; the caller then takes the direct gather.
bool conv_transpose2d_gemm(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W,
                           int C_out, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw, int groups,
                           int Ho, int Wo, Tensor& Y) {
    const char* op = "conv_transpose2d_forward";
    const Dtype dt = X.dtype;
    const Dtype cdt = dt == Dtype::BF16 ? Dtype::FP32 : dt;
    const std::size_t es = esize(dt), ces = esize(cdt);
    const int kk = kH * kW, HW = H * W, Cgi = C_in / groups, Cgo = C_out / groups, M = Cgo * kk;
    const std::uint64_t per_image = std::uint64_t(C_out) * kk * HW;
    constexpr std::uint64_t kBudget = 256ull << 20;
    if (per_image * ces > kBudget || per_image > 0x7fffffffull) return false;
    const Device dev = X.device;
    const int nb = static_cast<int>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(N, kBudget / (per_image * ces))));
    Tensor cols = Tensor::empty_on(dev, nb, static_cast<int>(per_image), cdt);
    for (int n0 = 0; n0 < N; n0 += nb) {
        const int nn = std::min(nb, N - n0);
        for (int g = 0; g < groups; ++g) {
            Gemm gm;
            gm.op = op;
            gm.dev = dev;
            gm.da = gm.db = dt;
            gm.dc = cdt;
            gm.a = at(Wt.data, std::size_t(g) * Cgi * M * es);
            gm.ta = true;
            gm.lda = M;
            gm.b = at(X.data, (std::size_t(n0) * C_in + std::size_t(g) * Cgi) * HW * es);
            gm.nb = true;
            gm.ldb = HW;
            gm.c = at(cols.data, std::size_t(g) * M * HW * ces);
            gm.ldc = HW;
            gm.m = M; gm.n = HW; gm.k = Cgi;
            gm.batch = nn;
            gm.sa = 0;
            gm.sb = static_cast<long long>(C_in) * HW;
            gm.sc = static_cast<long long>(per_image);
            gemm(gm);
        }
        const void* bias_p = opt(bias);
        const std::uint8_t flags = static_cast<std::uint8_t>((bias_p ? 1u : 0u) | (cdt != dt ? 2u : 0u));
        run_vision(op, dev, MI_COL2IM2D, dt, flags, std::uint64_t(nn) * C_out * Ho * Wo, false,
                   {cols.data, bias_p, at(Y.data, std::size_t(n0) * C_out * Ho * Wo * es)},
                   {i32(nn), i32(C_out), i32(H), i32(W), i32(kH), i32(kW), i32(sh), i32(sw), i32(ph), i32(pw), i32(dh),
                    i32(dw), i32(Ho), i32(Wo)});
    }
    return true;
}

void fill_vtable_vision(detail::OpsVTable& v) {
    fill(v.deform_conv2d_forward, &deform_conv2d_forward);
    fill(v.modulated_conv2d_forward, &modulated_conv2d_forward);
    fill(v.modulated_conv2d_backward, &modulated_conv2d_backward);
    fill(v.conv2d_backward_weight, &conv2d_backward_weight);
}

}  // namespace brotensor::gpu
