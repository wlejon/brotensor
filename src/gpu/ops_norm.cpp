// Normalisations and softmax on every GPU backend: the LayerNorm family
// (vector, batched inference with and without beta, FP16 inference, training
// with caches and both backwards), RMSNorm, per-head L2 norm, pixel norm, the
// vector / row softmax with its backward, and the fused residual-add and
// AdaLN-modulate norms. One MIR kernel (kernels/mir_norm), one workgroup per
// row, FP32 accumulation, two-pass variance. Contracts: FP32 / FP16 / BF16
// storage, LayerNorm caches (Mean_R, Rstd_R) in FP32, RMSNorm gamma in X's
// dtype or FP32, gradients of gamma / beta accumulated (+=).

#include "launch.h"
#include "ops.h"
#include "select.h"
#include "../kernels/mir_norm.h"
#include "../kernels/op_codes.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::gpu {

namespace {

struct NormArgs {
    const char* op = "norm";
    const void* x = nullptr;
    const void* y = nullptr;
    const void* g = nullptr;
    const void* b = nullptr;
    const void* xh = nullptr;
    const void* s0 = nullptr;
    const void* s1 = nullptr;
    std::uint32_t rows = 0;
    std::uint32_t d = 0;
    float eps = 1e-5f;
    float rstd = 0.0f;
};

struct NormDtypes {
    Dtype x, g, y;
};

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

void require_fp(Dtype dt, const char* op) {
    if (dt != Dtype::FP32 && dt != Dtype::FP16 && dt != Dtype::BF16) {
        fail(op, "unsupported dtype (expected FP32/FP16/BF16)");
    }
}

NormDtypes norm_dts(Dtype dx, Dtype dg, Dtype dy, const char* op) {
    require_fp(dx, op);
    if ((dg == dx && dy == dx) ||
        (dg == Dtype::FP32 && dy == dx && (dx == Dtype::FP16 || dx == Dtype::BF16)) ||
        (dx == Dtype::FP32 && dg == Dtype::FP32 && dy == Dtype::FP16)) {
        return {dx, dg, dy};
    }
    fail(op, "unsupported dtype combination");
}

void run(Device dev, NormDtypes dts, std::uint32_t mode, const NormArgs& a) {
    if (a.rows == 0 || a.d == 0) return;
    const bool cols = (mode >= NORM_COL_LN);
    int lanes = 1;
    if (!cols) {
        lanes = kernels::vec_lanes_norm(dts.x, dts.y, dts.g, a.d, addr(a.x), addr(a.y), addr(a.g), addr(a.b),
                                        addr(a.xh), (mode == NORM_SOFTMAX) ? addr(a.s0) : 0u);
        // The modulate's scale and shift load like gamma.
        if (mode == NORM_LN_MOD) {
            while (lanes > 1 && !(kernels::lanes_ptr_ok(addr(a.s0), dts.g, lanes) &&
                                  kernels::lanes_ptr_ok(addr(a.s1), dts.g, lanes))) {
                lanes = (lanes == 8) ? 4 : 1;
            }
        }
    }
    const std::uint8_t flags = kernels::NormMirFlags{
        a.g != nullptr, a.b != nullptr, a.xh != nullptr, a.s0 != nullptr, a.s1 != nullptr}.pack();
    Launch l;
    l.op = a.op;
    l.dev = dev;
    l.key = {kernels::MirKind::Norm, mode, dts.x, dts.y, static_cast<std::uint8_t>(lanes), dts.g, flags};
    const std::uint32_t groups = cols ? (a.d + 31u) / 32u : a.rows;
    l.grid.x = (std::min)(groups, 65535u);
    // A row norm reads x and writes y; a column reduction reads x.
    l.bytes = static_cast<double>(a.rows) * a.d *
              static_cast<double>(dtype_size_bytes(dts.x) + (cols ? 0 : dtype_size_bytes(dts.y)));
    launch(l, {a.x, a.y, a.g, a.b, a.xh, a.s0, a.s1, a.rows, a.d, a.eps, a.rstd});
}

std::uint32_t u32(long long v, const char* op) {
    if (v < 0 || v > 0x7fffffffLL) fail(op, "dimension out of range");
    return static_cast<std::uint32_t>(v);
}

void ensure(Tensor& t, int r, int c, Dtype dt) {
    if (t.rows != r || t.cols != c || t.dtype != dt) t.resize(r, c, dt);
}

// A gradient accumulator: kept when it already has n elements of dt,
// otherwise reshaped like `like` and zeroed.
void ensure_grad(Tensor& g, const Tensor& like, long long n, Dtype dt) {
    if (g.size() != n || g.dtype != dt) {
        g.resize(like.rows, like.cols, dt);
        g.zero();
    }
}

void column_grads(const char* op, Device dev, NormDtypes dts, std::uint32_t mode, const void* x, const void* xh,
                  const void* s1, Tensor& dG, Tensor* dB, std::uint32_t rows, std::uint32_t d) {
    NormArgs a{op};
    a.x = x;
    a.xh = xh;
    a.s1 = s1;
    a.g = dG.data;
    a.b = dB ? dB->data : nullptr;
    a.rows = rows;
    a.d = d;
    run(dev, dts, mode, a);
}

void layernorm_rows(const char* op, const Tensor& X, const Tensor& gamma, const Tensor* beta, Tensor& Y,
                    Tensor* Xhat, Tensor* Mean, Tensor* Rstd, float eps) {
    const bool has_g = gamma.size() > 0 && gamma.data != nullptr;
    const bool has_b = beta != nullptr && beta->size() > 0 && beta->data != nullptr;
    if ((has_g && gamma.size() != X.cols) || (has_b && beta->size() != X.cols)) {
        fail(op, "gamma / beta must have X.cols elements");
    }
    if ((has_g && gamma.dtype != X.dtype) || (has_b && beta->dtype != X.dtype)) {
        fail(op, "gamma / beta dtype must match X");
    }
    NormArgs a{op};
    a.x = X.data;
    a.y = Y.data;
    a.g = has_g ? gamma.data : nullptr;
    a.b = has_b ? beta->data : nullptr;
    a.xh = Xhat ? Xhat->data : nullptr;
    a.s0 = Mean ? Mean->data : nullptr;
    a.s1 = Rstd ? Rstd->data : nullptr;
    a.rows = u32(X.rows, op);
    a.d = u32(X.cols, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, has_g ? gamma.dtype : X.dtype, Y.dtype, op), NORM_LN, a);
}

// ─── LayerNorm ─────────────────────────────────────────────────────────────

void layernorm_forward_inference_batched(const Tensor& X, const Tensor& gamma, const Tensor* beta, Tensor& Y,
                                         float eps) {
    constexpr const char* op = "layernorm_forward_inference_batched";
    require_fp(X.dtype, op);
    // FP32 X may write a pre-typed FP16 Y; anything else gets X's dtype.
    if (Y.rows != X.rows || Y.cols != X.cols ||
        (Y.dtype != X.dtype && !(X.dtype == Dtype::FP32 && Y.dtype == Dtype::FP16))) {
        Y.resize(X.rows, X.cols, X.dtype);
    }
    layernorm_rows(op, X, gamma, beta, Y, nullptr, nullptr, nullptr, eps);
}

void layernorm_forward_inference_batched_fp16(const Tensor& X, const Tensor& gamma, const Tensor* beta, Tensor& Y,
                                              float eps) {
    constexpr const char* op = "layernorm_forward_inference_batched_fp16";
    if (X.dtype != Dtype::FP16) fail(op, "all tensors must be FP16");
    ensure(Y, X.rows, X.cols, Dtype::FP16);
    layernorm_rows(op, X, gamma, beta, Y, nullptr, nullptr, nullptr, eps);
}

void layernorm_forward_batched_with_caches(const Tensor& X, const Tensor& gamma, const Tensor& beta, Tensor& Y,
                                           Tensor& Xhat, Tensor& Mean, Tensor& Rstd, float eps) {
    constexpr const char* op = "layernorm_forward_batched_with_caches";
    require_fp(X.dtype, op);
    ensure(Y, X.rows, X.cols, X.dtype);
    ensure(Xhat, X.rows, X.cols, X.dtype);
    ensure(Mean, X.rows, 1, Dtype::FP32);
    ensure(Rstd, X.rows, 1, Dtype::FP32);
    layernorm_rows(op, X, gamma, &beta, Y, &Xhat, &Mean, &Rstd, eps);
}

void layernorm_forward(const Tensor& x, const Tensor& gamma, const Tensor& beta, Tensor& y, Tensor& xhat,
                       float& mean_out, float& rstd_out, float eps) {
    constexpr const char* op = "layernorm_forward";
    require_fp(x.dtype, op);
    ensure(y, x.rows, x.cols, x.dtype);
    ensure(xhat, x.rows, x.cols, x.dtype);
    if (x.size() == 0) {
        mean_out = 0.0f;
        rstd_out = 0.0f;
        return;
    }
    // The vector as one row; mean and rstd come back to the host (a sync).
    const Tensor xr = Tensor::view(x.device, x.data, 1, x.size(), x.dtype);
    Tensor yr = Tensor::view(y.device, y.data, 1, x.size(), y.dtype);
    Tensor hr = Tensor::view(xhat.device, xhat.data, 1, x.size(), xhat.dtype);
    const Tensor gr = Tensor::view(gamma.device, gamma.data, 1, gamma.size(), gamma.dtype);
    const Tensor br = Tensor::view(beta.device, beta.data, 1, beta.size(), beta.dtype);
    Tensor stats = Tensor::empty_on(x.device, 2, 1, Dtype::FP32);
    Tensor m = Tensor::view(x.device, stats.data, 1, 1, Dtype::FP32);
    Tensor r = Tensor::view(x.device, static_cast<char*>(stats.data) + 4, 1, 1, Dtype::FP32);
    layernorm_rows(op, xr, gr, &br, yr, &hr, &m, &r, eps);
    const std::vector<float> h = stats.to_host_vector();
    mean_out = h[0];
    rstd_out = h[1];
}

void layernorm_backward_batched_with_caches(const Tensor& dY, const Tensor& Xhat, const Tensor& gamma,
                                            const Tensor& Rstd, Tensor& dX, Tensor& dGamma, Tensor& dBeta) {
    constexpr const char* op = "layernorm_backward_batched_with_caches";
    require_fp(dY.dtype, op);
    if (Xhat.dtype != dY.dtype || gamma.dtype != dY.dtype) fail(op, "Xhat / gamma dtype must match dY");
    if (Rstd.dtype != Dtype::FP32) fail(op, "Rstd_R must be FP32");
    const std::uint32_t R = u32(dY.rows, op), D = u32(dY.cols, op);
    if (Xhat.rows != dY.rows || Xhat.cols != dY.cols || gamma.size() != dY.cols || Rstd.size() != dY.rows) {
        fail(op, "shape mismatch");
    }
    ensure(dX, dY.rows, dY.cols, dY.dtype);
    ensure_grad(dGamma, gamma, D, dY.dtype);
    ensure_grad(dBeta, gamma, D, dY.dtype);
    const NormDtypes id = norm_dts(dY.dtype, dY.dtype, dY.dtype, op);
    NormArgs a{op};
    a.x = dY.data;
    a.y = dX.data;
    a.g = gamma.data;
    a.xh = Xhat.data;
    a.s1 = Rstd.data;
    a.rows = R;
    a.d = D;
    run(dY.device, id, NORM_LN_BWD, a);
    column_grads(op, dY.device, id, NORM_COL_LN, dY.data, Xhat.data, nullptr, dGamma, &dBeta, R, D);
}

void layernorm_backward(const Tensor& dY, const Tensor& xhat, const Tensor& gamma, float rstd, Tensor& dX,
                        Tensor& dGamma, Tensor& dBeta) {
    constexpr const char* op = "layernorm_backward";
    require_fp(dY.dtype, op);
    if (xhat.dtype != dY.dtype || gamma.dtype != dY.dtype) fail(op, "xhat / gamma dtype must match dY");
    const std::uint32_t n = u32(dY.size(), op);
    if (xhat.size() != dY.size() || gamma.size() != dY.size()) fail(op, "size mismatch");
    ensure(dX, dY.rows, dY.cols, dY.dtype);
    ensure_grad(dGamma, gamma, n, dY.dtype);
    ensure_grad(dBeta, gamma, n, dY.dtype);
    const NormDtypes id = norm_dts(dY.dtype, dY.dtype, dY.dtype, op);
    NormArgs a{op};
    a.x = dY.data;
    a.y = dX.data;
    a.g = gamma.data;
    a.xh = xhat.data;
    a.rows = 1;
    a.d = n;
    a.rstd = rstd;
    run(dY.device, id, NORM_LN_BWD, a);
    column_grads(op, dY.device, id, NORM_COL_LN, dY.data, xhat.data, nullptr, dGamma, &dBeta, 1, n);
}

// ─── RMSNorm, L2 norm, pixel norm ──────────────────────────────────────────

void rms_norm_forward(const Tensor& X, const Tensor& gamma, float eps, Tensor& Y) {
    constexpr const char* op = "rms_norm_forward";
    require_fp(X.dtype, op);
    const bool has_g = gamma.size() > 0 && gamma.data != nullptr;
    if (has_g && gamma.dtype != X.dtype && gamma.dtype != Dtype::FP32) {
        fail(op, "gamma.dtype must match X.dtype or be FP32");
    }
    if (has_g && gamma.size() != X.cols) fail(op, "gamma must have D elements");
    ensure(Y, X.rows, X.cols, X.dtype);
    NormArgs a{op};
    a.x = X.data;
    a.y = Y.data;
    a.g = has_g ? gamma.data : nullptr;
    a.rows = u32(X.rows, op);
    a.d = u32(X.cols, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, has_g ? gamma.dtype : X.dtype, X.dtype, op), NORM_RMS, a);
}

void rms_norm_backward(const Tensor& X, const Tensor& gamma, const Tensor& dY, float eps, Tensor& dX,
                       Tensor& dGamma) {
    constexpr const char* op = "rms_norm_backward";
    require_fp(X.dtype, op);
    if (dY.dtype != X.dtype) fail(op, "dY.dtype must match X.dtype");
    if (gamma.dtype != X.dtype && gamma.dtype != Dtype::FP32) fail(op, "gamma.dtype must match X.dtype or be FP32");
    if (dY.rows != X.rows || dY.cols != X.cols) fail(op, "dY shape mismatch");
    if (gamma.size() != X.cols) fail(op, "gamma must have D elements");
    ensure(dX, X.rows, X.cols, X.dtype);
    ensure_grad(dGamma, gamma, X.cols, gamma.dtype);
    if (X.rows == 0 || X.cols == 0) return;
    const NormDtypes id = norm_dts(X.dtype, gamma.dtype, X.dtype, op);
    Tensor rr = Tensor::empty_on(X.device, X.rows, 1, Dtype::FP32);
    NormArgs a{op};
    a.x = X.data;
    a.xh = dY.data;
    a.y = dX.data;
    a.g = gamma.data;
    a.s1 = rr.data;
    a.rows = u32(X.rows, op);
    a.d = u32(X.cols, op);
    a.eps = eps;
    run(X.device, id, NORM_RMS_BWD, a);
    column_grads(op, X.device, id, NORM_COL_RMS, X.data, dY.data, rr.data, dGamma, nullptr, a.rows, a.d);
}

void pixel_norm_forward(const Tensor& X, float eps, Tensor& Y) {
    constexpr const char* op = "pixel_norm_forward";
    require_fp(X.dtype, op);
    ensure(Y, X.rows, X.cols, X.dtype);
    NormArgs a{op};
    a.x = X.data;
    a.y = Y.data;
    a.rows = u32(X.rows, op);
    a.d = u32(X.cols, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, X.dtype, X.dtype, op), NORM_RMS, a);
}

void pixel_norm_backward(const Tensor& X, const Tensor& dY, float eps, Tensor& dX) {
    constexpr const char* op = "pixel_norm_backward";
    require_fp(X.dtype, op);
    if (dY.dtype != X.dtype || dY.rows != X.rows || dY.cols != X.cols) fail(op, "dY must match X");
    ensure(dX, X.rows, X.cols, X.dtype);
    NormArgs a{op};
    a.x = X.data;
    a.xh = dY.data;
    a.y = dX.data;
    a.rows = u32(X.rows, op);
    a.d = u32(X.cols, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, X.dtype, X.dtype, op), NORM_RMS_BWD, a);
}

void l2_norm_forward(const Tensor& X, int head_dim, int num_heads, float eps, Tensor& Y) {
    constexpr const char* op = "l2_norm_forward";
    require_fp(X.dtype, op);
    if (head_dim <= 0 || num_heads <= 0 || X.cols != head_dim * num_heads) {
        fail(op, "X.cols must equal head_dim * num_heads");
    }
    ensure(Y, X.rows, X.cols, X.dtype);
    NormArgs a{op};
    a.x = X.data;
    a.y = Y.data;
    a.rows = u32(static_cast<long long>(X.rows) * num_heads, op);
    a.d = u32(head_dim, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, X.dtype, X.dtype, op), NORM_L2, a);
}

void l2_norm_backward(const Tensor& X, int head_dim, int num_heads, float eps, const Tensor& dY, Tensor& dX) {
    constexpr const char* op = "l2_norm_backward";
    require_fp(X.dtype, op);
    if (dY.dtype != X.dtype) fail(op, "dY must match X.dtype");
    if (head_dim <= 0 || num_heads <= 0 || X.cols != head_dim * num_heads || dY.size() != X.size()) {
        fail(op, "X.cols must equal head_dim * num_heads and dY match X");
    }
    ensure(dX, X.rows, X.cols, X.dtype);
    NormArgs a{op};
    a.x = X.data;
    a.xh = dY.data;
    a.y = dX.data;
    a.rows = u32(static_cast<long long>(X.rows) * num_heads, op);
    a.d = u32(head_dim, op);
    a.eps = eps;
    run(X.device, norm_dts(X.dtype, X.dtype, X.dtype, op), NORM_L2_BWD, a);
}

// ─── Fused residual-add and modulate norms ─────────────────────────────────

// h += r (rounded to h's dtype, written back), then Y = rms_norm(h) * gamma.
void residual_rms_norm_forward(Tensor& h, const Tensor& r, const Tensor& gamma, float eps, Tensor& Y) {
    constexpr const char* op = "residual_rms_norm_forward";
    require_fp(h.dtype, op);
    if (r.dtype != h.dtype || r.size() != h.size()) fail(op, "r must match h");
    if (gamma.dtype != h.dtype && gamma.dtype != Dtype::FP32) fail(op, "gamma.dtype must match h.dtype or be FP32");
    if (gamma.size() == 0 || h.size() % gamma.size() != 0) fail(op, "h must be rows of gamma.size() elements");
    ensure(Y, h.rows, h.cols, h.dtype);
    NormArgs a{op};
    a.x = h.data;
    a.y = Y.data;
    a.g = gamma.data;
    a.xh = r.data;
    a.d = u32(gamma.size(), op);
    a.rows = u32(h.size() / gamma.size(), op);
    a.eps = eps;
    run(h.device, norm_dts(h.dtype, gamma.dtype, h.dtype, op), NORM_RES_RMS, a);
}

// x += r (written back), then Y = layernorm(x) * gamma + beta.
void residual_layernorm_forward(Tensor& x, const Tensor& r, const Tensor& gamma, const Tensor& beta, float eps,
                                Tensor& Y) {
    constexpr const char* op = "residual_layernorm_forward";
    require_fp(x.dtype, op);
    if (r.dtype != x.dtype || r.size() != x.size()) fail(op, "r must match x");
    if (gamma.dtype != x.dtype || beta.dtype != x.dtype) fail(op, "gamma / beta dtype must match x");
    if (gamma.size() == 0 || beta.size() != gamma.size() || x.size() % gamma.size() != 0) {
        fail(op, "x must be rows of gamma.size() elements");
    }
    ensure(Y, x.rows, x.cols, x.dtype);
    NormArgs a{op};
    a.x = x.data;
    a.y = Y.data;
    a.g = gamma.data;
    a.b = beta.data;
    a.xh = r.data;
    a.d = u32(gamma.size(), op);
    a.rows = u32(x.size() / gamma.size(), op);
    a.eps = eps;
    run(x.device, norm_dts(x.dtype, x.dtype, x.dtype, op), NORM_RES_LN, a);
}

// Y = (layernorm(x) [* gamma] [+ beta]) * (1 + scale) + shift, scale and shift per column.
void layernorm_modulate_forward(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Tensor& scale,
                                const Tensor& shift, float eps, Tensor& Y) {
    constexpr const char* op = "layernorm_modulate_forward";
    require_fp(x.dtype, op);
    const bool has_g = gamma.size() > 0 && gamma.data != nullptr;
    const bool has_b = beta.size() > 0 && beta.data != nullptr;
    if ((has_g && gamma.dtype != x.dtype) || (has_b && beta.dtype != x.dtype) ||
        scale.dtype != x.dtype || shift.dtype != x.dtype) {
        fail(op, "gamma / beta / scale / shift dtype must match x");
    }
    const long long D = scale.size();
    if (D == 0 || (has_g && gamma.size() != D) || (has_b && beta.size() != D) ||
        shift.size() != D || x.size() % D != 0) {
        fail(op, "x must be rows of D elements, scale / shift (and optional gamma / beta) D each");
    }
    ensure(Y, x.rows, x.cols, x.dtype);
    NormArgs a{op};
    a.x = x.data;
    a.y = Y.data;
    a.g = has_g ? gamma.data : nullptr;
    a.b = has_b ? beta.data : nullptr;
    a.s0 = scale.data;
    a.s1 = shift.data;
    a.d = u32(D, op);
    a.rows = u32(x.size() / D, op);
    a.eps = eps;
    run(x.device, norm_dts(x.dtype, x.dtype, x.dtype, op), NORM_LN_MOD, a);
}

// ─── softmax ───────────────────────────────────────────────────────────────

void softmax_forward(const Tensor& logits, Tensor& probs, const float* d_mask) {
    constexpr const char* op = "softmax_forward";
    require_fp(logits.dtype, op);
    ensure(probs, logits.rows, logits.cols, logits.dtype);
    NormArgs a{op};
    a.x = logits.data;
    a.y = probs.data;
    a.s0 = d_mask;
    a.rows = 1;
    a.d = u32(logits.size(), op);
    run(logits.device, norm_dts(logits.dtype, logits.dtype, logits.dtype, op), NORM_SOFTMAX, a);
}

void softmax_rows_forward(const Tensor& X, Tensor& Y, int rows, int cols) {
    constexpr const char* op = "softmax_rows_forward";
    require_fp(X.dtype, op);
    ensure(Y, X.rows, X.cols, X.dtype);
    if (rows <= 0 || cols <= 0) return;
    if (static_cast<long long>(rows) * cols > X.size()) fail(op, "rows * cols exceeds X");
    if (kernels::plan_softmax_long_rows(X, Y, rows, cols, topk_dispatch(X.device))) return;
    NormArgs a{op};
    a.x = X.data;
    a.y = Y.data;
    a.rows = u32(rows, op);
    a.d = u32(cols, op);
    run(X.device, norm_dts(X.dtype, X.dtype, X.dtype, op), NORM_SOFTMAX, a);
}

void softmax_backward(const Tensor& probs, const Tensor& dProbs, Tensor& dLogits) {
    constexpr const char* op = "softmax_backward";
    require_fp(probs.dtype, op);
    if (dProbs.dtype != probs.dtype || dProbs.size() != probs.size()) fail(op, "dProbs must match probs");
    ensure(dLogits, probs.rows, probs.cols, probs.dtype);
    NormArgs a{op};
    a.x = probs.data;
    a.xh = dProbs.data;
    a.y = dLogits.data;
    a.rows = 1;
    a.d = u32(probs.size(), op);
    run(probs.device, norm_dts(probs.dtype, probs.dtype, probs.dtype, op), NORM_SM_BWD, a);
}

}  // namespace

void column_sum_accumulate(const Tensor& X, Tensor& out) {
    constexpr const char* op = "column_sum";
    if (out.dtype != X.dtype || out.size() != X.cols) fail(op, "out must have X.cols elements of X's dtype");
    const NormDtypes id = norm_dts(X.dtype, X.dtype, X.dtype, op);
    column_grads(op, X.device, id, NORM_COL_SUM, X.data, nullptr, nullptr, out, nullptr, u32(X.rows, op),
                 u32(X.cols, op));
}

void fill_vtable_norm(detail::OpsVTable& v) {
    fill(v.layernorm_forward, &layernorm_forward);
    fill(v.layernorm_backward, &layernorm_backward);
    fill(v.layernorm_forward_inference_batched, &layernorm_forward_inference_batched);
    fill(v.layernorm_forward_inference_batched_fp16, &layernorm_forward_inference_batched_fp16);
    fill(v.layernorm_forward_batched_with_caches, &layernorm_forward_batched_with_caches);
    fill(v.layernorm_backward_batched_with_caches, &layernorm_backward_batched_with_caches);
    fill(v.rms_norm_forward, &rms_norm_forward);
    fill(v.rms_norm_backward, &rms_norm_backward);
    fill(v.pixel_norm_forward, &pixel_norm_forward);
    fill(v.pixel_norm_backward, &pixel_norm_backward);
    fill(v.l2_norm_forward, &l2_norm_forward);
    fill(v.l2_norm_backward, &l2_norm_backward);
    fill(v.residual_rms_norm_forward, &residual_rms_norm_forward);
    fill(v.residual_layernorm_forward, &residual_layernorm_forward);
    fill(v.layernorm_modulate_forward, &layernorm_modulate_forward);
    fill(v.softmax_forward, &softmax_forward);
    fill(v.softmax_rows_forward, &softmax_rows_forward);
    fill(v.softmax_backward, &softmax_backward);
}


}  // namespace brotensor::gpu
