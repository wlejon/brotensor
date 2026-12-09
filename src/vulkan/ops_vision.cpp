// Vulkan vision-model ops for brovisionml: torchvision's modulated deformable
// convolution (BiRefNet), StyleGAN3's modulated_conv2d, and conv_transpose2d
// as a GEMM plus overlap-add (ops_conv.cpp's entry point calls it; the direct
// gather stays as the fallback). Every operand in X's dtype (FP32 / FP16 /
// BF16), FP32 accumulation, outputs resized and overwritten.
//
// * deform_conv2d: per image, group and slab of output pixels, a bilinear
//   im2col (misc.comp MI_DEFORM_COL) and the GEMM W_g col; bias by channel.
// * modulated_conv2d: the per-sample weights and demodulation coefficients in
//   one pass (MI_MODW), then one grouped conv2d with groups = N over the batch
//   seen as a single N * C_in channel image.
// * conv2d_backward_weight and modulated_conv2d_backward (GAN inversion in
//   brovisionml needs the latter): im2col slabs (MI_DEFORM_COL without
//   offsets) and dW += dY col^T through gemm(); the demodulation's chain rule,
//   ds and dW in misc.comp; dX is conv2d_backward_input with w''.
// * conv_transpose2d: cols (C_out kH kW, H W) = Wt_g^T X_g per image and group
//   through gemm(), then the 2D overlap-add gather (MI_COL2IM2D).

#include "detail/gemm.h"
#include "detail/kernels.h"
#include "detail/spatial.h"
#include "shaders/op_codes.h"
#include "vk_mir_cache.h"
#include "../kernels/mir_vision.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/ops.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

void conv2d_backward_input(const Tensor& Wt, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                           int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                           Tensor& dX);                                       // ops_conv.cpp

namespace {

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

std::int32_t i32(long long v) { return static_cast<std::int32_t>(v); }
std::uint64_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }

void run_vision(DeviceCtx& d, std::uint32_t code, Dtype dt, std::uint8_t flags, std::uint64_t items, bool per_group,
                std::span<const std::uint64_t> ptrs, std::span<const std::int32_t> ints, std::span<const float> flts) {
    if (items == 0) return;
    const MirKernel mk = mir_kernel(d, MirKey{MirKind::Vision, code, dt, dt, 1, dt, flags});
    const std::uint32_t gx = per_group
        ? static_cast<std::uint32_t>(std::min<std::uint64_t>(items, 65535))
        : mir_groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kVisionBlock);
    mir_dispatch_args(d, mk, gx, ptrs, ints, flts);
}

const void* opt(const Tensor* t) { return t && t->data && t->size() > 0 ? t->data : nullptr; }

}  // namespace

// ─── deformable convolution ────────────────────────────────────────────────

void deform_conv2d_forward(const Tensor& X, const Tensor& offset, const Tensor* mask, const Tensor& Wt,
                           const Tensor* bias, int N, int C_in, int H, int W, int C_out, int kH, int kW, int stride_h,
                           int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups, int deform_groups,
                           Tensor& Y) {
    const char* op = "deform_conv2d_forward";
    const Dtype dt = X.dtype;
    dt_code(dt, op);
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
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != dt) Y.resize(N, static_cast<int>(out_cols), dt);
    if (N == 0) return;

    DeviceCtx& d = device_of(X);
    const std::uint64_t es = esize(dt);
    // Pixel slabs keep col at <= 32 Mi elements (a multiple of 64 pixels).
    long long pcn = std::max<long long>(1, (32ll << 20) / Kd);
    if (pcn < P) pcn = std::max<long long>(64, pcn / 64 * 64);
    pcn = std::min<long long>(pcn, P);
    Tensor col = Tensor::empty_on(X.device, static_cast<int>(Kd), static_cast<int>(pcn), dt);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            for (int p0 = 0; p0 < P; p0 += static_cast<int>(pcn)) {
                const int np = static_cast<int>(std::min<long long>(pcn, P - p0));
                const std::uint64_t off_ptr = addr(offset.data) + std::uint64_t(n) * deform_groups * 2 * kk * P * es;
                const std::uint64_t mask_ptr = opt(mask) ? addr(mask->data) + std::uint64_t(n) * deform_groups * kk * P * es : 0;
                const std::uint64_t ptrs[] = {
                    addr(X.data) + std::uint64_t(n) * C_in * H * W * es, off_ptr, mask_ptr, addr(col.data)};
                const std::int32_t ints[] = {
                    i32(Cgi), i32(H), i32(W), i32(Wo), i32(P), i32(kH), i32(kW),
                    static_cast<std::int32_t>(static_cast<std::uint32_t>(stride_h) | (static_cast<std::uint32_t>(stride_w) << 16)),
                    static_cast<std::int32_t>(static_cast<std::uint32_t>(pad_h) | (static_cast<std::uint32_t>(pad_w) << 16)),
                    static_cast<std::int32_t>(static_cast<std::uint32_t>(dil_h) | (static_cast<std::uint32_t>(dil_w) << 16)),
                    i32(C_in / deform_groups), i32(g * Cgi), i32(p0), i32(np)};
                const std::uint8_t flags = static_cast<std::uint8_t>(1u | (mask_ptr != 0 ? 2u : 0u));
                run_vision(d, MI_DEFORM_COL, dt, flags, std::uint64_t(Kd) * np, false, ptrs, ints, {});
                GemmArgs gm;
                gm.op = op;
                gm.a = addr(Wt.data) + std::uint64_t(g) * Cgo * Kd * es;
                gm.b = addr(col.data);
                gm.c = addr(Y.data) + (std::uint64_t(n) * C_out + std::uint64_t(g) * Cgo) * P * es + std::uint64_t(p0) * es;
                gm.da = gm.db = gm.dc = dt;
                gm.m = Cgo; gm.n = np; gm.k = static_cast<int>(Kd);
                gm.lda = static_cast<int>(Kd); gm.ldb = np; gm.ldc = P;
                gm.nb = true;
                gemm(d, gm);
            }
        }
    }
    if (opt(bias)) {
        for (int n = 0; n < N; ++n) {
            Tensor yn = Tensor::view(Y.device, static_cast<char*>(Y.data) + std::size_t(n) * out_cols * es, 1,
                                     static_cast<int>(out_cols), dt);
            ::brotensor::gpu::add_channel_bias_inplace(yn, *bias, C_out, P);
        }
    }
}

// ─── StyleGAN3 modulated convolution ───────────────────────────────────────

void modulated_conv2d_forward(const Tensor& X, const Tensor& W, const Tensor& s, int N, int C_in, int H, int Wd,
                              int C_out, int kH, int kW, int pad_h, int pad_w, bool demodulate, float eps,
                              Tensor& dcoef, Tensor& Y) {
    const char* op = "modulated_conv2d_forward";
    const Dtype dt = X.dtype;
    dt_code(dt, op);
    need(op, W.dtype == dt && s.dtype == dt, "W/s dtype must match X");
    const long long wk = static_cast<long long>(C_in) * kH * kW;
    need(op, N >= 0 && C_in > 0 && C_out > 0 && kH > 0 && kW > 0 && pad_h >= 0 && pad_w >= 0, "bad dimension");
    need(op, X.rows == N && X.cols == static_cast<long long>(C_in) * H * Wd, "X shape mismatch");
    need(op, W.rows == C_out && W.cols == wk, "W shape mismatch");
    need(op, s.rows == N && s.cols == C_in, "s shape mismatch");
    const int Ho = H + 2 * pad_h - (kH - 1), Wo = Wd + 2 * pad_w - (kW - 1);
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    if (dcoef.rows != N || dcoef.cols != C_out || dcoef.dtype != Dtype::FP32) dcoef.resize(N, C_out, Dtype::FP32);
    const long long out_cols = static_cast<long long>(C_out) * Ho * Wo;
    need(op, out_cols <= 0x7fffffffLL, "output too large");
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != dt) Y.resize(N, static_cast<int>(out_cols), dt);
    if (N == 0) return;
    need(op, N <= 65535, "N above 65535");

    DeviceCtx& d = device_of(X);
    Tensor Wn = Tensor::empty_on(X.device, N * C_out, static_cast<int>(wk), dt);
    const std::uint64_t ptrs[] = {addr(W.data), addr(s.data), addr(Wn.data), addr(dcoef.data)};
    const std::int32_t ints[] = {i32(N), i32(C_out), i32(C_in), i32(kH * kW)};
    const float flts[] = {eps};
    run_vision(d, MI_MODW, dt, static_cast<std::uint8_t>(demodulate ? 1u : 0u),
               std::uint64_t(N) * C_out, true, ptrs, ints, flts);

    Conv2dArgs a;
    a.op = op;
    a.x = addr(X.data); a.w = addr(Wn.data); a.y = addr(Y.data);
    a.dt = dt;
    a.n = 1; a.cin = N * C_in; a.h = H; a.wd = Wd; a.cout = N * C_out;
    a.kh = kH; a.kw = kW; a.ph = pad_h; a.pw = pad_w;
    a.groups = N;
    conv2d(d, a);
}

// ─── weight gradients through im2col ───────────────────────────────────────

namespace {

// col (Cgi kH kW, np) of image `x` (C_in, H, W), input channels from
// ic_base, output pixels [p0, p0 + np): MI_DEFORM_COL without offsets.
void im2col(DeviceCtx& d, Dtype dt, std::uint64_t x, std::uint64_t col, int Cgi, int H, int W, int Ho, int Wo, int kH,
            int kW, int sh, int sw, int ph, int pw, int dh, int dw, int ic_base, int p0, int np, const char* /*op*/) {
    const std::uint64_t ptrs[] = {x, 0, 0, col};
    const std::int32_t ints[] = {
        i32(Cgi), i32(H), i32(W), i32(Wo), i32(static_cast<long long>(Ho) * Wo), i32(kH), i32(kW),
        static_cast<std::int32_t>(static_cast<std::uint32_t>(sh) | (static_cast<std::uint32_t>(sw) << 16)),
        static_cast<std::int32_t>(static_cast<std::uint32_t>(ph) | (static_cast<std::uint32_t>(pw) << 16)),
        static_cast<std::int32_t>(static_cast<std::uint32_t>(dh) | (static_cast<std::uint32_t>(dw) << 16)),
        1, i32(ic_base), i32(p0), i32(np)};
    run_vision(d, MI_DEFORM_COL, dt, 0, std::uint64_t(Cgi) * kH * kW * np, false, ptrs, ints, {});
}

// Pixel slab for a col of `rows` rows: <= 32 Mi elements, a multiple of 64.
int slab(long long rows, int P) {
    long long pcn = std::max<long long>(1, (32ll << 20) / std::max<long long>(rows, 1));
    if (pcn < P) pcn = std::max<long long>(64, pcn / 64 * 64);
    return static_cast<int>(std::min<long long>(pcn, P));
}

// dW_g (Cgo, Kd) (+)= dY_g (Cgo, P) col^T over every image, pixel slab by
// slab: C in `dc` at address `dw` (row pitch Kd), A / col in `dt`.
void weight_grad(DeviceCtx& d, Dtype dt, Dtype dc, std::uint64_t x, std::uint64_t dy, std::uint64_t dw, int n_img,
                 std::uint64_t x_img_stride, std::uint64_t dy_img_stride, std::uint64_t dw_img_stride, int C_in,
                 int H, int W, int C_out, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dwl, int groups,
                 bool accumulate, const char* op) {
    const int Ho = (H + 2 * ph - dh * (kH - 1) - 1) / sh + 1, Wo = (W + 2 * pw - dwl * (kW - 1) - 1) / sw + 1;
    const int P = Ho * Wo, Cgi = C_in / groups, Cgo = C_out / groups;
    const long long Kd = static_cast<long long>(Cgi) * kH * kW;
    const int np_max = slab(Kd, P);
    const std::uint64_t es = esize(dt), ces = esize(dc);
    Tensor col = Tensor::empty_on(::brotensor::Device::vulkan(d.index()), static_cast<int>(Kd), np_max, dt);
    for (int n = 0; n < n_img; ++n) {
        for (int g = 0; g < groups; ++g) {
            for (int p0 = 0; p0 < P; p0 += np_max) {
                const int np = std::min(np_max, P - p0);
                im2col(d, dt, x + n * x_img_stride, addr(col.data), Cgi, H, W, Ho, Wo, kH, kW, sh, sw, ph, pw, dh, dwl,
                       g * Cgi, p0, np, op);
                GemmArgs gm;
                gm.op = op;
                gm.a = dy + n * dy_img_stride + (std::uint64_t(g) * Cgo * P + p0) * es;
                gm.b = addr(col.data);
                gm.c = dw + n * dw_img_stride + std::uint64_t(g) * Cgo * Kd * ces;
                gm.da = gm.db = dt; gm.dc = dc;
                gm.m = Cgo; gm.n = static_cast<int>(Kd); gm.k = np;
                gm.lda = P; gm.ldb = np; gm.ldc = static_cast<int>(Kd);
                gm.epi = (accumulate || p0 > 0) ? EPI_ACCUM : EPI_STORE;
                gemm(d, gm);
            }
        }
    }
}

}  // namespace

// dWt (C_out, C_in / groups kH kW) += sum over images of dY_g col_g^T,
// accumulated in dWt's (= X's) dtype one pixel slab at a time.
void conv2d_backward_weight(const Tensor& X, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                            int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                            Tensor& dWt) {
    const char* op = "conv2d_backward_weight";
    const Dtype dt = X.dtype;
    dt_code(dt, op);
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
    const std::uint64_t es = esize(dt);
    // Each image accumulates onto dWt (the contract: caller zeros).
    weight_grad(device_of(X), dt, dt, addr(X.data), addr(dY.data), addr(dWt.data), N,
                std::uint64_t(C_in) * H * W * es, std::uint64_t(C_out) * Ho * Wo * es, 0, C_in, H, W, C_out, kH, kW,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups, true, op);
}

// Per sample: dw'' (FP32) from im2col, dw' through the demodulation, ds and
// (when dW is committed) dW from dw', dX through conv2d_backward_input with
// w'' over the batch as one grouped convolution.
void modulated_conv2d_backward(const Tensor& X, const Tensor& W, const Tensor& s, const Tensor& dcoef, const Tensor& dY,
                               int N, int C_in, int H, int Wd, int C_out, int kH, int kW, int pad_h, int pad_w,
                               bool demodulate, float eps, Tensor& dX, Tensor& dW, Tensor& ds) {
    const char* op = "modulated_conv2d_backward";
    (void)eps;   // the forward's coefficients come in as dcoef
    const Dtype dt = X.dtype;
    dt_code(dt, op);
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
    if (dX.rows != N || dX.cols != static_cast<long long>(C_in) * H * Wd || dX.dtype != dt) {
        dX.resize(N, static_cast<int>(static_cast<long long>(C_in) * H * Wd), dt);
    }
    if (ds.rows != N || ds.cols != C_in || ds.dtype != dt) ds.resize(N, C_in, dt);
    if (N == 0) return;
    DeviceCtx& d = device_of(X);
    const ::brotensor::Device dev = X.device;
    const std::uint64_t es = esize(dt);

    // w'' from the forward's coefficients, then dX = conv2d_backward_input.
    Tensor Wn = Tensor::empty_on(dev, N * C_out, static_cast<int>(wk), dt);
    const std::uint64_t modw_ptrs[] = {addr(W.data), addr(s.data), addr(Wn.data), addr(dcoef.data)};
    const std::int32_t mod_ints[] = {i32(N), i32(C_out), i32(C_in), i32(kH * kW)};
    const float modw_flts[] = {0.0f};
    const std::uint8_t modw_flags = static_cast<std::uint8_t>((demodulate ? 1u : 0u) | 2u);
    run_vision(d, MI_MODW, dt, modw_flags, std::uint64_t(N) * C_out, true, modw_ptrs, mod_ints, modw_flts);
    Tensor dXv = Tensor::view(dev, dX.data, 1, static_cast<int>(static_cast<long long>(N) * C_in * H * Wd), dt);
    const Tensor dYv = Tensor::view(dev, dY.data, 1, static_cast<int>(static_cast<long long>(N) * C_out * Ho * Wo), dt);
    vulkan::conv2d_backward_input(Wn, dYv, 1, N * C_in, H, Wd, N * C_out, kH, kW, 1, 1, pad_h, pad_w, 1, 1, N, dXv);

    // dw'' (N, C_out, wk) FP32: each sample its own weight gradient.
    Tensor dwp = Tensor::empty_on(dev, N * C_out, static_cast<int>(wk), Dtype::FP32);
    weight_grad(d, dt, Dtype::FP32, addr(X.data), addr(dY.data), addr(dwp.data), N,
                std::uint64_t(C_in) * H * Wd * es, std::uint64_t(C_out) * Ho * Wo * es,
                std::uint64_t(C_out) * wk * 4u, C_in, H, Wd, C_out, kH, kW, 1, 1, pad_h, pad_w, 1, 1, 1, false, op);
    if (demodulate) {
        const std::uint64_t bwd_ptrs[] = {addr(W.data), addr(s.data), addr(dwp.data), addr(dcoef.data)};
        run_vision(d, MI_MODW_BWD, dt, 0, std::uint64_t(N) * C_out, true, bwd_ptrs, mod_ints, {});   // dw'' -> dw'
    }
    const std::uint64_t ds_ptrs[] = {addr(W.data), addr(dwp.data), addr(ds.data)};
    run_vision(d, MI_MODW_DS, dt, 0, std::uint64_t(N) * C_in, false, ds_ptrs, mod_ints, {});
    if (want_dW) {
        const std::uint64_t dw_ptrs[] = {addr(s.data), addr(dwp.data), addr(dW.data)};
        run_vision(d, MI_MODW_DW, dt, 0, std::uint64_t(C_out) * wk, false, dw_ptrs, mod_ints, {});
    }
}

// ─── conv_transpose2d as GEMM + overlap-add ────────────────────────────────

// Called by ops_conv.cpp's conv_transpose2d_forward after its checks, with Y
// sized. Returns false (nothing recorded) when one image's columns would
// exceed the 256 MiB budget; the caller then takes the direct gather.
bool conv_transpose2d_gemm(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W,
                           int C_out, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw, int groups,
                           int Ho, int Wo, Tensor& Y) {
    const char* op = "conv_transpose2d_forward";
    const Dtype dt = X.dtype;
    const Dtype cdt = dt == Dtype::BF16 ? Dtype::FP32 : dt;
    const std::uint64_t es = esize(dt), ces = esize(cdt);
    const int kk = kH * kW, HW = H * W, Cgi = C_in / groups, Cgo = C_out / groups, M = Cgo * kk;
    const std::uint64_t per_image = std::uint64_t(C_out) * kk * HW;
    constexpr std::uint64_t kBudget = 256ull << 20;
    if (per_image * ces > kBudget || per_image > 0x7fffffffull) return false;
    DeviceCtx& d = device_of(X);
    const int nb = static_cast<int>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(N, kBudget / (per_image * ces))));
    Tensor cols = Tensor::empty_on(X.device, nb, static_cast<int>(per_image), cdt);
    for (int n0 = 0; n0 < N; n0 += nb) {
        const int nn = std::min(nb, N - n0);
        for (int g = 0; g < groups; ++g) {
            GemmArgs gm;
            gm.op = op;
            gm.da = gm.db = dt;
            gm.dc = cdt;
            gm.a = addr(Wt.data) + std::uint64_t(g) * Cgi * M * es;
            gm.ta = true;
            gm.lda = M;
            gm.b = addr(X.data) + (std::uint64_t(n0) * C_in + std::uint64_t(g) * Cgi) * HW * es;
            gm.nb = true;
            gm.ldb = HW;
            gm.c = addr(cols.data) + std::uint64_t(g) * M * HW * ces;
            gm.ldc = HW;
            gm.m = M; gm.n = HW; gm.k = Cgi;
            gm.batch = nn;
            gm.sa = 0;
            gm.sb = static_cast<long long>(C_in) * HW;
            gm.sc = static_cast<long long>(per_image);
            gemm(d, gm);
        }
        const std::uint64_t bias_ptr = opt(bias) ? addr(bias->data) : 0;
        const std::uint64_t ptrs[] = {addr(cols.data), bias_ptr, addr(Y.data) + std::uint64_t(n0) * C_out * Ho * Wo * es};
        const std::int32_t ints[] = {i32(nn), i32(C_out), i32(H), i32(W), i32(kH), i32(kW), i32(sh), i32(sw),
                                     i32(ph), i32(pw), i32(dh), i32(dw), i32(Ho), i32(Wo)};
        const std::uint8_t flags = static_cast<std::uint8_t>((bias_ptr != 0 ? 1u : 0u) | (cdt != dt ? 2u : 0u));
        run_vision(d, MI_COL2IM2D, dt, flags, std::uint64_t(nn) * C_out * Ho * Wo, false, ptrs, ints, {});
    }
    return true;
}

void fill_vulkan_vtable_vision(::brotensor::detail::OpsVTable& v) {
    v.deform_conv2d_forward = &deform_conv2d_forward;
    v.modulated_conv2d_forward = &modulated_conv2d_forward;
    v.modulated_conv2d_backward = &modulated_conv2d_backward;
    v.conv2d_backward_weight = &conv2d_backward_weight;
}

}  // namespace brotensor::detail::vulkan
