// The diffusion UNet ResBlock on every GPU backend, forward (FP32 / FP16 /
// BF16 weights, or INT8 ones with per-output-channel scales) and backward,
// composed from the shared GroupNorm and gpu::conv2d. Contracts follow the CPU
// reference (src/cpu/resblock.cpp).
//
// h1 = SiLU(GN(X)); h2 = conv3x3(h1) + b1 (+ t_emb_shift); h3 = SiLU(GN(h2));
// Y = skip + conv3x3(h3) + b2, skip = X or conv1x1(X) + bskip. GN + SiLU is
// one fused pass; a per-channel t_emb shift (or a per-sample one with N = 1)
// is folded into conv1's bias; the skip is written to Y first and conv2
// accumulates onto it, so no pass re-reads Y.

#include "common.h"
#include "conv.h"
#include "ops.h"

namespace brotensor::gpu {

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

// Whether the shift is per sample ((N, C_out), N > 1) rather than per channel.
bool shift_per_sample(const char* op, const Tensor* t_emb_shift, int N, int C_out) {
    if (!t_emb_shift) return false;
    const Tensor& t = *t_emb_shift;
    if (t.rows == N && t.cols == C_out) return N > 1;
    if (!((t.rows == C_out && t.cols == 1) || (t.rows == 1 && t.cols == C_out) || t.size() == C_out)) {
        fail(op, "t_emb_shift shape must be (N, C_out) or (C_out,)");
    }
    return false;
}

Conv2d conv(const char* op, Device dev, Dtype dt, const void* x, const void* w, const void* bias, const void* scale,
            void* y, int N, int cin, int cout, int H, int W, int k) {
    Conv2d c;
    c.op = op;
    c.dev = dev;
    c.dt = dt;
    c.x = x; c.w = w; c.bias = bias; c.scale = scale; c.y = y;
    c.n = N; c.cin = cin; c.h = H; c.wd = W; c.cout = cout;
    c.kh = c.kw = k;
    c.ph = c.pw = k / 2;
    return c;
}

void resblock(const char* op, const Tensor& X, const Tensor& gamma1, const Tensor& beta1, const Tensor& W1,
              const Tensor* s1, const Tensor* b1, const Tensor* t_emb_shift, const Tensor& gamma2,
              const Tensor& beta2, const Tensor& W2, const Tensor* s2, const Tensor* b2, const Tensor* Wskip,
              const Tensor* sskip, const Tensor* bskip, int N, int C_in, int C_out, int H, int W, int num_groups,
              float eps, Tensor& Y) {
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    const bool q8 = s1 != nullptr;
    need(op, num_groups > 0 && C_in % num_groups == 0 && C_out % num_groups == 0,
         "num_groups must divide C_in and C_out");
    need(op, Wskip != nullptr || C_in == C_out, "Wskip required when C_in != C_out");
    for (const Tensor* t : {&gamma1, &beta1, &gamma2, &beta2, b1, b2, bskip, t_emb_shift}) {
        need(op, t == nullptr || t->dtype == dt, "all parameters must share X's dtype");
    }
    for (const Tensor* t : {&W1, &W2, Wskip}) {
        need(op, t == nullptr || t->dtype == (q8 ? Dtype::INT8 : dt),
             q8 ? "W1 / W2 / Wskip must be INT8" : "all parameters must share X's dtype");
    }
    if (q8) {
        need(op, dt == Dtype::FP16, "X must be FP16");
        need(op, s2 != nullptr && (!Wskip || sskip != nullptr), "every INT8 weight needs its scales");
        for (const Tensor* t : {s1, s2, Wskip ? sskip : nullptr}) {
            need(op, t == nullptr || (t->dtype == Dtype::FP32 && t->size() == C_out),
                 "scales must be FP32 with C_out elements");
        }
    }
    need(op, gamma1.size() == C_in && beta1.size() == C_in, "gamma1/beta1 must have C_in elements");
    need(op, gamma2.size() == C_out && beta2.size() == C_out, "gamma2/beta2 must have C_out elements");
    need(op, W1.size() == 9LL * C_out * C_in && W2.size() == 9LL * C_out * C_out, "W1 / W2 must be 3x3 OIHW");
    need(op, !Wskip || Wskip->size() == static_cast<long long>(C_out) * C_in, "Wskip must be (C_out, C_in)");
    need(op, !b1 || b1->size() == C_out, "b1 must have C_out elements");
    need(op, !b2 || b2->size() == C_out, "b2 must have C_out elements");
    need(op, !bskip || bskip->size() == C_out, "bskip must have C_out elements");
    const long long hw = static_cast<long long>(H) * W;
    need(op, X.size() >= N * C_in * hw, "X is smaller than N*C_in*H*W");
    const bool shift_n = shift_per_sample(op, t_emb_shift, N, C_out);
    Y.device = X.device;
    ensure(Y, N, static_cast<int>(C_out * hw), dt);
    if (N == 0 || hw == 0) return;
    const Device dev = X.device;

    Tensor h1 = Tensor::empty_on(dev, N, static_cast<int>(C_in * hw), dt);
    group_norm(op, dev, X.data, gamma1.data, beta1.data, h1.data, dt, N, C_in, static_cast<int>(hw), num_groups, eps,
               true);

    // conv1's bias, with a per-channel shift folded in.
    Tensor bias1;
    const void* b1p = data(b1);
    if (t_emb_shift && !shift_n) {
        bias1 = Tensor::empty_on(dev, C_out, 1, dt);
        if (b1) {
            copy_d2d(*b1, 0, bias1, 0, C_out);
            add_inplace(bias1, *t_emb_shift);
        } else {
            copy_d2d(*t_emb_shift, 0, bias1, 0, C_out);
        }
        b1p = bias1.data;
    }
    Tensor h2 = Tensor::empty_on(dev, N, static_cast<int>(C_out * hw), dt);
    conv2d(conv(op, dev, dt, h1.data, W1.data, b1p, data(s1), h2.data, N, C_in, C_out, H, W, 3));
    if (shift_n) add_channel_bias_inplace(h2, *t_emb_shift, N * C_out, static_cast<int>(hw));
    h1 = Tensor();

    group_norm(op, dev, h2.data, gamma2.data, beta2.data, h2.data, dt, N, C_out, static_cast<int>(hw), num_groups, eps,
               true);

    if (Wskip) {
        conv2d(conv(op, dev, dt, X.data, Wskip->data, data(bskip), data(sskip), Y.data, N, C_in, C_out, H, W, 1));
    } else {
        copy_d2d(X, 0, Y, 0, static_cast<int>(N * C_in * hw));
    }
    Conv2d c2 = conv(op, dev, dt, h2.data, W2.data, data(b2), data(s2), Y.data, N, C_out, C_out, H, W, 3);
    c2.accum = true;
    conv2d(c2);
}

void resblock_forward(const Tensor& X, const Tensor& gamma1, const Tensor& beta1, const Tensor& W1, const Tensor* b1,
                      const Tensor* t_emb_shift, const Tensor& gamma2, const Tensor& beta2, const Tensor& W2,
                      const Tensor* b2, const Tensor* Wskip, const Tensor* bskip, int N, int C_in, int C_out, int H,
                      int W, int num_groups, float eps, Tensor& Y) {
    resblock("resblock_forward", X, gamma1, beta1, W1, nullptr, b1, t_emb_shift, gamma2, beta2, W2, nullptr, b2,
             Wskip, nullptr, bskip, N, C_in, C_out, H, W, num_groups, eps, Y);
}

void resblock_forward_int8w_fp16(const Tensor& X, const Tensor& gamma1, const Tensor& beta1, const Tensor& W1,
                                 const Tensor& s1, const Tensor* b1, const Tensor* t_emb_shift, const Tensor& gamma2,
                                 const Tensor& beta2, const Tensor& W2, const Tensor& s2, const Tensor* b2,
                                 const Tensor* Wskip, const Tensor* sskip, const Tensor* bskip, int N, int C_in,
                                 int C_out, int H, int W, int num_groups, float eps, Tensor& Y) {
    resblock("resblock_forward_int8w_fp16", X, gamma1, beta1, W1, &s1, b1, t_emb_shift, gamma2, beta2, W2, &s2, b2,
             Wskip, sskip, bskip, N, C_in, C_out, H, W, num_groups, eps, Y);
}

// Row n of an (N, cols) tensor of dt, as a (1, cols) view.
Tensor row_view(const Tensor& t, int n, int cols, Dtype dt) {
    return Tensor::view(t.device, static_cast<char*>(t.data) + std::size_t(n) * cols * dtype_size_bytes(dt), 1, cols,
                        dt);
}

// Recomputes h1 = SiLU(GN1(X)), h2 = conv1(h1) (+ shift), h3 = SiLU(GN2(h2)),
// then runs conv2 / SiLU / GN2 / conv1 / SiLU / GN1 backwards and the skip
// path. dX is overwritten; every parameter gradient (and dt_emb_shift)
// accumulates.
void resblock_backward(const Tensor& X, const Tensor& gamma1, const Tensor& beta1, const Tensor& W1, const Tensor* b1,
                       const Tensor* t_emb_shift, const Tensor& gamma2, const Tensor& beta2, const Tensor& W2,
                       const Tensor* /*b2*/, const Tensor* Wskip, const Tensor* /*bskip*/, int N, int C_in, int C_out,
                       int H, int W, int num_groups, float eps, const Tensor& dY, Tensor& dX, Tensor& dGamma1,
                       Tensor& dBeta1, Tensor& dW1, Tensor* db1, Tensor* dt_emb_shift, Tensor& dGamma2,
                       Tensor& dBeta2, Tensor& dW2, Tensor* db2, Tensor* dWskip, Tensor* dbskip) {
    constexpr const char* op = "resblock_backward";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    need(op, num_groups > 0 && C_in % num_groups == 0 && C_out % num_groups == 0,
         "num_groups must divide C_in and C_out");
    need(op, Wskip != nullptr || C_in == C_out, "Wskip required when C_in != C_out");
    for (const Tensor* t : {&dY, &gamma1, &beta1, &W1, &gamma2, &beta2, &W2, b1, Wskip, t_emb_shift}) {
        need(op, t == nullptr || t->dtype == dt, "all tensors must share X's dtype");
    }
    need(op, W1.size() == 9LL * C_out * C_in && W2.size() == 9LL * C_out * C_out, "W1 / W2 must be 3x3 OIHW");
    need(op, !Wskip || Wskip->size() == static_cast<long long>(C_out) * C_in, "Wskip must be (C_out, C_in)");
    const int hw = H * W;
    need(op, dY.rows == N && dY.cols == C_out * hw, "dY shape mismatch");
    need(op, X.size() >= static_cast<long long>(N) * C_in * hw, "X is smaller than N*C_in*H*W");
    const bool shift_rows = t_emb_shift && t_emb_shift->rows == N && t_emb_shift->cols == C_out;
    shift_per_sample(op, t_emb_shift, N, C_out);  // shape check
    if (t_emb_shift && dt_emb_shift) {
        need(op, dt_emb_shift->dtype == dt && dt_emb_shift->size() == t_emb_shift->size(),
             "dt_emb_shift must match t_emb_shift");
    }
    dX.device = X.device;
    ensure(dX, N, C_in * hw, dt);
    if (N == 0 || hw == 0) return;
    const Device dev = X.device;
    auto tmp = [&](int c) { return Tensor::empty_on(dev, N, c * hw, dt); };
    // Outputs the shared ops size themselves, placed on the device first.
    auto out = [&] {
        Tensor t;
        t.device = dev;
        return t;
    };

    // Recompute the forward's intermediates.
    Tensor h1p = tmp(C_in), h1 = tmp(C_in), h2 = tmp(C_out), h3p = tmp(C_out), h3 = tmp(C_out);
    group_norm(op, dev, X.data, gamma1.data, beta1.data, h1p.data, dt, N, C_in, hw, num_groups, eps, false);
    silu_forward(h1p, h1);
    conv2d_forward(h1, W1, b1, N, C_in, H, W, C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, h2);
    if (t_emb_shift) {
        if (shift_rows) {
            add_channel_bias_inplace(h2, *t_emb_shift, N * C_out, hw);
        } else {
            for (int n = 0; n < N; ++n) {
                Tensor row = row_view(h2, n, C_out * hw, dt);
                add_channel_bias_inplace(row, *t_emb_shift, C_out, hw);
            }
        }
    }
    group_norm(op, dev, h2.data, gamma2.data, beta2.data, h3p.data, dt, N, C_out, hw, num_groups, eps, false);
    silu_forward(h3p, h3);

    // conv2, SiLU2, GN2.
    Tensor dh3 = out(), dh3p = out(), dh2 = out();
    conv2d_backward_input(W2, dY, N, C_out, H, W, C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, dh3);
    conv2d_backward_weight(h3, dY, N, C_out, H, W, C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, dW2);
    if (db2) conv2d_backward_bias(dY, N, C_out, H, W, *db2);
    silu_backward(h3p, dh3, dh3p);
    group_norm_backward(h2, gamma2, dh3p, N, C_out, H, W, num_groups, eps, dh2, dGamma2, dBeta2);

    // The time-embedding shift: dh2 summed over the pixels (and the batch).
    if (t_emb_shift && dt_emb_shift) {
        if (shift_rows) {
            for (int n = 0; n < N; ++n) {
                Tensor out = Tensor::view(dev, static_cast<char*>(dt_emb_shift->data) +
                                                   std::size_t(n) * C_out * dtype_size_bytes(dt),
                                          C_out, 1, dt);
                conv2d_backward_bias(row_view(dh2, n, C_out * hw, dt), 1, C_out, H, W, out);
            }
        } else {
            Tensor out = Tensor::view(dev, dt_emb_shift->data, C_out, 1, dt);
            conv2d_backward_bias(dh2, N, C_out, H, W, out);
        }
    }

    // conv1, SiLU1, GN1 (dX overwritten), then the skip path.
    Tensor dh1 = out(), dh1p = out();
    conv2d_backward_input(W1, dh2, N, C_in, H, W, C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, dh1);
    conv2d_backward_weight(h1, dh2, N, C_in, H, W, C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, dW1);
    if (db1) conv2d_backward_bias(dh2, N, C_out, H, W, *db1);
    silu_backward(h1p, dh1, dh1p);
    group_norm_backward(X, gamma1, dh1p, N, C_in, H, W, num_groups, eps, dX, dGamma1, dBeta1);
    if (!Wskip) {
        add_inplace(dX, dY);
        return;
    }
    Tensor dxs = out();
    conv2d_backward_input(*Wskip, dY, N, C_in, H, W, C_out, 1, 1, 1, 1, 0, 0, 1, 1, 1, dxs);
    if (dWskip) conv2d_backward_weight(X, dY, N, C_in, H, W, C_out, 1, 1, 1, 1, 0, 0, 1, 1, 1, *dWskip);
    if (dbskip) conv2d_backward_bias(dY, N, C_out, H, W, *dbskip);
    add_inplace(dX, dxs);
}

}  // namespace

void fill_vtable_resblock(detail::OpsVTable& v) {
    fill(v.resblock_forward, &resblock_forward);
    fill(v.resblock_forward_int8w_fp16, &resblock_forward_int8w_fp16);
    fill(v.resblock_backward, &resblock_backward);
}

}  // namespace brotensor::gpu
