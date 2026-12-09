// The dense attention path (attention.h) and the projection-fused attention
// ops with materialised probabilities on every GPU backend:
// self_attention_bias_forward (T5 / ALiBi biases), cross_attention_forward,
// cross_attention_forward_with_attn (head-averaged map + logit bias),
// cross_attention_forward_train, mha_forward, attention_forward (one head),
// self_attention_forward(_train), rel_pos_bias_xl_forward, SAM's decomposed
// relative-position attention (global and windowed), and the INT8-weight
// (W8A16) T5 and flash projection ops over the quantised linear. Contracts follow
// the CPU reference (src/cpu/self_attention_bias.cpp, cross_attention.cpp,
// ops_impl.cpp): projections, scores, probabilities and the per-head outputs
// are FP32 whatever the activations' dtype; X, the weights and the biases
// share one dtype (FP32 / FP16 / BF16); O (and AttnAvg) come out in X's
// dtype; masks are valid where >= 0.5.
//
// Every op is: Q, K, V = X Wq^T + bq, ... (gpu::gemm, FP32 result), the dense
// path into an FP32 Yconcat, O = Yconcat Wo^T + bo (FP32), then
// MirKind::AttnAux's cast with the query gating.

#include "attention.h"
#include "common.h"
#include "ops.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/ops/flash_attention.h>
#include <brotensor/ops/linear.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void* ptr(std::uint64_t a) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)); }

// FP32 scores per pass: 256 MiB.
constexpr std::size_t kScoreBudget = std::size_t(64) << 20;

}  // namespace

void dense_attention(const AttnProblem& p, const DenseExtras& x) {
    if (p.lq <= 0) return;
    require_fp(p.dt, p.op);
    const int group = p.hq / p.hkv;
    const Dtype dt = p.dt;
    const bool f32 = dt == Dtype::FP32;
    if (x.probs && !f32) fail(p.op, "probabilities need FP32");
    const std::uint64_t es = f32 ? 4u : 2u;
    const float scale = std::isnan(x.scale) ? static_cast<float>(1.0 / std::sqrt(double(p.hd))) : x.scale;

    const std::size_t per_head = static_cast<std::size_t>(p.lq) * static_cast<std::size_t>(p.lk);
    const int hpp = static_cast<int>(std::max<std::size_t>(
        1, std::min<std::size_t>(group == 1 ? p.hq : group, kScoreBudget / std::max<std::size_t>(per_head, 1))));
    int rows = p.lq;
    if (per_head > kScoreBudget) {
        rows = static_cast<int>(std::max<std::size_t>(1, kScoreBudget / static_cast<std::size_t>(p.lk)));
        if (rows >= 64) rows = rows / 64 * 64;
    }

    Tensor S, P;
    if (!x.probs) {
        const long long n = static_cast<long long>(rows == p.lq ? hpp : 1) * rows * p.lk;
        S = Tensor::empty_on(p.dev, static_cast<int>(n), 1, Dtype::FP32);
        if (!f32) P = Tensor::empty_on(p.dev, static_cast<int>(n), 1, dt);
    }

    const bool rel = x.rel_h != 0;
    if (rel && (p.mask || x.bias || x.grid_h <= 0 || x.grid_w <= 0 || x.grid_h > 0xffff || x.grid_w > 0xffff ||
                x.grid_h * x.grid_w != p.lq)) {
        fail(p.op, "bad decomposed rel-pos problem");
    }
    const std::uint32_t bias_mode = rel ? 2u : (x.bias ? 1u : 0u);
    const std::uint8_t sm_flags =
        static_cast<std::uint8_t>((p.mask ? 1u : 0u) | (x.qmask ? 2u : 0u) | (x.mask_ge ? 4u : 0u));
    const MirKey ks{MirKind::AttnSoftmax, bias_mode, dt, Dtype::FP32, 1, Dtype::FP32, sm_flags};
    const std::uint64_t sm_bias = rel ? x.rel_h : x.bias, sm_mask = rel ? x.rel_w : p.mask;
    const std::uint32_t sm_bhs =
        rel ? static_cast<std::uint32_t>(x.grid_w) | (static_cast<std::uint32_t>(x.grid_h) << 16)
            : static_cast<std::uint32_t>(x.bias_hs < 0 ? static_cast<long long>(p.lq) * p.lk : x.bias_hs);

    auto pass = [&](int h0, int nh, int r0, int nr) {
        const std::uint64_t kv_off = static_cast<std::uint64_t>(h0 / group) * p.hd * es;
        const long long nrk = static_cast<long long>(nr) * p.lk;
        const std::uint64_t s_addr =
            x.probs ? x.probs + (static_cast<std::uint64_t>(h0) * p.lq + r0) * p.lk * 4u : addr(S.data);
        const std::uint64_t p_addr = (x.probs || f32) ? s_addr : addr(P.data);

        Gemm g;
        g.op = p.op;
        g.dev = p.dev;
        g.a = ptr(p.q + (static_cast<std::uint64_t>(r0) * p.ldq + static_cast<std::uint64_t>(h0) * p.hd) * es);
        g.b = ptr(p.k + kv_off);
        g.c = ptr(s_addr);
        g.da = g.db = dt;
        g.dc = Dtype::FP32;
        g.m = nr;
        g.n = p.lk;
        g.k = p.hd;
        g.lda = p.ldq;
        g.ldb = p.ldk;
        g.ldc = p.lk;
        g.batch = nh;
        g.sa = p.hd;
        g.sb = group == 1 ? p.hd : 0;
        g.sc = nrk;
        gemm(g);

        const std::uint32_t sm_rows = static_cast<std::uint32_t>(nh * nr);
        launch_args(launch_1d(p.op, p.dev, ks, std::max<std::uint32_t>(1u, std::min<std::uint32_t>(65535u, sm_rows))),
                    {ptr(s_addr), ptr(p_addr), ptr(sm_bias), ptr(sm_mask), ptr(x.qmask)},
                    {static_cast<std::int32_t>(sm_rows), p.lk, nr, h0, p.lk, p.lk, r0,
                     static_cast<std::int32_t>(sm_bhs)},
                    {scale});

        Gemm o;
        o.op = p.op;
        o.dev = p.dev;
        o.a = ptr(p_addr);
        o.b = ptr(p.v + kv_off);
        o.c = ptr(p.o + (static_cast<std::uint64_t>(r0) * p.ldo + static_cast<std::uint64_t>(h0) * p.hd) * es);
        o.da = (x.probs || f32) ? Dtype::FP32 : dt;
        o.db = o.dc = dt;
        o.m = nr;
        o.n = p.hd;
        o.k = p.lk;
        o.lda = p.lk;
        o.ldb = p.ldk;
        o.ldc = p.ldo;
        o.nb = true;   // V stored (K = lk, N = hd)
        o.batch = nh;
        o.sa = nrk;
        o.sb = group == 1 ? p.hd : 0;
        o.sc = p.hd;
        gemm(o);
    };

    for (int h = 0; h < p.hq;) {
        const int nh = rows < p.lq ? 1 : std::min(hpp, group == 1 ? p.hq - h : group - h % group);
        for (int r0 = 0; r0 < p.lq; r0 += rows) pass(h, nh, r0, std::min(rows, p.lq - r0));
        h += nh;
    }
}

namespace {

bool present(const Tensor* t) { return t && t->data && t->size() > 0; }

void ensure_on(Tensor& t, int rows, int cols, Dtype dt, Device dev) {
    if (t.data == nullptr) t.device = dev;   // a fresh output from inside the backend
    ensure(t, rows, cols, dt);
}

// Y(M, N) FP32 = X(M, K) W(N, K)^T + b, X and W of one dtype; b (N) in that
// dtype too (the 16-bit -> FP32 GEMM reads its bias in the operands' dtype).
void project32(const char* op, const Tensor& X, const Tensor& W, const Tensor* b, Tensor& Y) {
    Gemm g;
    g.op = op;
    g.dev = X.device;
    g.a = X.data;
    g.b = W.data;
    g.c = Y.data;
    g.da = X.dtype;
    g.db = W.dtype;
    g.dc = Dtype::FP32;
    if (present(b)) {
        if (b->dtype != X.dtype || b->size() != W.rows) {
            fail(op, "a projection bias must have W.rows elements of X's dtype");
        }
        g.bias = b->data;
    }
    g.m = X.rows;
    g.n = W.rows;
    g.k = X.cols;
    g.lda = X.cols;
    g.ldb = W.cols;
    g.ldc = W.rows;
    gemm(g);
}

void aux(const char* op, std::uint32_t mode, const void* x, const Tensor& y, const void* mask, std::uint32_t rows,
         std::uint32_t n) {
    const MirKey key{MirKind::AttnAux, mode, y.dtype, Dtype::FP32, 1, Dtype::FP32,
                     static_cast<std::uint8_t>(mask != nullptr ? 1u : 0u)};
    const std::uint64_t total = mode == AUX_ROW_GATE ? std::uint64_t(rows) * n : n;
    const std::uint32_t gx = static_cast<std::uint32_t>(std::clamp<std::uint64_t>((total + 255u) / 256u, 1u, 65535u));
    launch_args(launch_1d(op, y.device, key, gx), {x, y.data, mask},
                {static_cast<std::int32_t>(rows), static_cast<std::int32_t>(n)});
}

struct ProjSpec {
    const char* op;
    const Tensor* X;
    const Tensor* C;                 // key / value source (X for self-attention)
    const Tensor *Wq, *Wk, *Wv, *Wo;
    const Tensor *bq = nullptr, *bk = nullptr, *bv = nullptr, *bo = nullptr;
    const float* kmask = nullptr;    // key validity (lk)
    const float* qmask = nullptr;    // query gating (lq): zero probabilities and O rows
    std::uint64_t bias = 0;          // FP32 logit bias
    long long bias_hs = -1;
    int H = 1;
    float scale = NAN;               // NaN = 1 / sqrt(hd)
    Tensor *Qh = nullptr, *Kh = nullptr, *Vh = nullptr;   // FP32 (H * L, hd)
    Tensor* Attnh = nullptr;         // FP32 (H * lq, lk)
    Tensor* Yc = nullptr;            // FP32 (lq, D)
    Tensor* AttnAvg = nullptr;       // X's dtype (lq, lk)
    Tensor* O = nullptr;             // X's dtype (lq, D)
};

void proj_attention(const ProjSpec& s) {
    const char* op = s.op;
    const Tensor &X = *s.X, &C = *s.C;
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    for (const Tensor* t : {s.C, s.Wq, s.Wk, s.Wv, s.Wo}) {
        if (t->dtype != dt) fail(op, "X, Ctx and the weights must share one dtype");
    }
    const int Lq = X.rows, Lk = C.rows, D = s.Wq->rows, H = s.H;
    if (H <= 0 || D % H != 0) fail(op, "num_heads must divide D");
    if (s.Wq->cols != X.cols || s.Wk->rows != D || s.Wv->rows != D || s.Wk->cols != C.cols ||
        s.Wv->cols != C.cols || s.Wo->rows != D || s.Wo->cols != D) {
        fail(op, "weight shapes do not match X / Ctx");
    }
    const int hd = D / H;
    const Device dev = X.device;
    ensure_on(*s.O, Lq, D, dt, dev);
    if (s.Qh) ensure_on(*s.Qh, H * Lq, hd, Dtype::FP32, dev);
    if (s.Kh) ensure_on(*s.Kh, H * Lk, hd, Dtype::FP32, dev);
    if (s.Vh) ensure_on(*s.Vh, H * Lk, hd, Dtype::FP32, dev);
    if (s.Attnh) ensure_on(*s.Attnh, H * Lq, Lk, Dtype::FP32, dev);
    if (s.Yc) ensure_on(*s.Yc, Lq, D, Dtype::FP32, dev);
    if (s.AttnAvg) ensure_on(*s.AttnAvg, Lq, Lk, dt, dev);
    if (Lq == 0 || D == 0) return;
    if (Lk == 0) {   // nothing to attend: the CPU leaves the outputs as resized; zero them
        for (Tensor* t : {s.O, s.Yc, s.AttnAvg}) {
            if (t && t->size() > 0) t->zero();
        }
        return;
    }

    Tensor Q = Tensor::empty_on(dev, Lq, D, Dtype::FP32);
    Tensor K = Tensor::empty_on(dev, Lk, D, Dtype::FP32);
    Tensor V = Tensor::empty_on(dev, Lk, D, Dtype::FP32);
    project32(op, X, *s.Wq, s.bq, Q);
    project32(op, C, *s.Wk, s.bk, K);
    project32(op, C, *s.Wv, s.bv, V);
    auto heads = [&](const Tensor& src, Tensor* dst, int L) {
        if (!dst) return;
        for (int h = 0; h < H; ++h) gpu::copy_d2d_strided(src, h * hd, D, *dst, h * L * hd, hd, hd, L);
    };
    heads(Q, s.Qh, Lq);
    heads(K, s.Kh, Lk);
    heads(V, s.Vh, Lk);

    Tensor yc_tmp, probs_tmp;
    Tensor& Yc = s.Yc ? *s.Yc : (yc_tmp = Tensor::empty_on(dev, Lq, D, Dtype::FP32));
    Tensor* probs = s.Attnh;
    if (!probs && s.AttnAvg) {
        probs_tmp = Tensor::empty_on(dev, H * Lq, Lk, Dtype::FP32);
        probs = &probs_tmp;
    }

    AttnProblem p;
    p.op = op;
    p.dev = dev;
    p.dt = Dtype::FP32;
    p.q = addr(Q.data);
    p.k = addr(K.data);
    p.v = addr(V.data);
    p.o = addr(Yc.data);
    p.mask = addr(s.kmask);
    p.lq = Lq;
    p.lk = Lk;
    p.ldq = p.ldk = p.ldo = D;
    p.hd = hd;
    p.hq = p.hkv = H;
    DenseExtras x;
    x.scale = s.scale;
    x.bias = s.bias;
    x.bias_hs = s.bias_hs;
    x.qmask = addr(s.qmask);
    x.mask_ge = true;
    x.probs = probs ? addr(probs->data) : 0;
    dense_attention(p, x);

    if (s.AttnAvg) {
        aux(op, AUX_HEAD_MEAN, probs->data, *s.AttnAvg, nullptr, static_cast<std::uint32_t>(H),
            static_cast<std::uint32_t>(Lq) * static_cast<std::uint32_t>(Lk));
    }

    // O = Yc Wo^T + bo in FP32 (in place in O for FP32), then the gated cast.
    Tensor o32_tmp, bo32;
    Tensor& O32 = dt == Dtype::FP32 ? *s.O : (o32_tmp = Tensor::empty_on(dev, Lq, D, Dtype::FP32));
    Gemm g;
    g.op = op;
    g.dev = dev;
    g.a = Yc.data;
    g.b = s.Wo->data;
    g.c = O32.data;
    g.da = Dtype::FP32;
    g.db = dt;
    g.dc = Dtype::FP32;
    g.round_a = true;   // Yc is ours: a 16-bit Wo may take it at 16 bits on the matrix units
    if (present(s.bo)) {
        if (s.bo->dtype != dt || s.bo->size() != D) fail(op, "bo must have D elements of X's dtype");
        if (dt == Dtype::FP32) {
            g.bias = s.bo->data;
        } else {
            bo32 = Tensor::empty_on(dev, D, 1, Dtype::FP32);   // a default Tensor would resize on the host
            gpu::cast(*s.bo, bo32, Dtype::FP32);
            g.bias = bo32.data;
        }
    }
    g.m = Lq;
    g.n = D;
    g.k = D;
    g.lda = D;
    g.ldb = D;
    g.ldc = D;
    gemm(g);
    if (dt != Dtype::FP32 || s.qmask) {
        aux(op, AUX_ROW_GATE, O32.data, *s.O, s.qmask, static_cast<std::uint32_t>(Lq), static_cast<std::uint32_t>(D));
    }
}

void self_attention_bias_forward(const Tensor& X, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv,
                                 const Tensor& Wo, const Tensor* bq, const Tensor* bk, const Tensor* bv,
                                 const Tensor* bo, const float* d_mask, const Tensor* attn_bias, int num_heads,
                                 float scale, Tensor& O) {
    constexpr const char* op = "self_attention_bias_forward";
    ProjSpec s{op, &X, &X, &Wq, &Wk, &Wv, &Wo, bq, bk, bv, bo};
    s.kmask = s.qmask = d_mask;
    s.H = num_heads;
    s.scale = scale;
    s.O = &O;
    if (present(attn_bias)) {
        const long long L = X.rows;
        if (attn_bias->dtype != Dtype::FP32) fail(op, "attn_bias must be FP32");
        if (num_heads <= 0 || attn_bias->size() != num_heads * L * L) fail(op, "attn_bias must be (num_heads*L, L)");
        s.bias = addr(attn_bias->data);
    }
    proj_attention(s);
}

void cross_attention_forward(const Tensor& X, const Tensor& Ctx, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv,
                             const Tensor& Wo, const float* d_mask, int num_heads, Tensor& O) {
    ProjSpec s{"cross_attention_forward", &X, &Ctx, &Wq, &Wk, &Wv, &Wo};
    s.kmask = d_mask;
    s.qmask = X.rows == Ctx.rows ? d_mask : nullptr;   // query gating only when Lq == Lk (the CPU's rule)
    s.H = num_heads;
    s.O = &O;
    proj_attention(s);
}

void cross_attention_forward_with_attn(const Tensor& X, const Tensor& Ctx, const Tensor& Wq, const Tensor& Wk,
                                       const Tensor& Wv, const Tensor& Wo, const float* d_mask,
                                       const Tensor* attn_logit_bias, int num_heads, Tensor& O, Tensor& AttnAvg) {
    constexpr const char* op = "cross_attention_forward_with_attn";
    ProjSpec s{op, &X, &Ctx, &Wq, &Wk, &Wv, &Wo};
    s.kmask = d_mask;   // keys only: no query gating
    s.H = num_heads;
    s.O = &O;
    s.AttnAvg = &AttnAvg;
    if (present(attn_logit_bias)) {
        if (attn_logit_bias->dtype != Dtype::FP32) fail(op, "attn_logit_bias must be FP32");
        if (attn_logit_bias->size() != static_cast<long long>(X.rows) * Ctx.rows) {
            fail(op, "attn_logit_bias must be (Lq, Lk)");
        }
        s.bias = addr(attn_logit_bias->data);
        s.bias_hs = 0;   // one bias for every head
    }
    proj_attention(s);
}

void mha_forward(const Tensor& X, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv, const Tensor& Wo,
                 const Tensor* bq, const Tensor* bk, const Tensor* bv, const Tensor* bo, const float* d_mask,
                 int num_heads, Tensor& Qh, Tensor& Kh, Tensor& Vh, Tensor& Attnh, Tensor& Yconcat, Tensor& O) {
    ProjSpec s{"mha_forward", &X, &X, &Wq, &Wk, &Wv, &Wo, bq, bk, bv, bo};
    s.kmask = s.qmask = d_mask;
    s.H = num_heads;
    s.Qh = &Qh;
    s.Kh = &Kh;
    s.Vh = &Vh;
    s.Attnh = &Attnh;
    s.Yc = &Yconcat;
    s.O = &O;
    proj_attention(s);
}

// Single-head self-attention with every intermediate kept (brogameagent's
// Attention layer): mha_forward with one head, so Q / K / V are the (N, D)
// projections, Attn (N, N), Y_pre_Wo = Attn V and O, all FP32.
void attention_forward(const Tensor& X, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv, const Tensor& Wo,
                       const float* d_mask, Tensor& Q, Tensor& K, Tensor& V, Tensor& Attn, Tensor& Y_pre_Wo,
                       Tensor& O) {
    ProjSpec s{"attention_forward", &X, &X, &Wq, &Wk, &Wv, &Wo};
    s.kmask = s.qmask = d_mask;
    s.H = 1;
    s.Qh = &Q;
    s.Kh = &K;
    s.Vh = &V;
    s.Attnh = &Attn;
    s.Yc = &Y_pre_Wo;
    s.O = &O;
    proj_attention(s);
}

// cross_attention_forward with the per-head caches the backward reads.
void cross_attention_forward_train(const Tensor& X, const Tensor& Ctx, const Tensor& Wq, const Tensor& Wk,
                                   const Tensor& Wv, const Tensor& Wo, const float* d_mask, int num_heads, Tensor& Qh,
                                   Tensor& Kh, Tensor& Vh, Tensor& Attnh, Tensor& Yconcat, Tensor& O) {
    ProjSpec s{"cross_attention_forward_train", &X, &Ctx, &Wq, &Wk, &Wv, &Wo};
    s.kmask = d_mask;
    s.qmask = X.rows == Ctx.rows ? d_mask : nullptr;
    s.H = num_heads;
    s.Qh = &Qh;
    s.Kh = &Kh;
    s.Vh = &Vh;
    s.Attnh = &Attnh;
    s.Yc = &Yconcat;
    s.O = &O;
    proj_attention(s);
}

void self_attention_forward_train(const Tensor& X, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv,
                                  const Tensor& Wo, const float* d_mask, int num_heads, Tensor& Qh, Tensor& Kh,
                                  Tensor& Vh, Tensor& Attnh, Tensor& Yconcat, Tensor& O) {
    gpu::mha_forward(X, Wq, Wk, Wv, Wo, nullptr, nullptr, nullptr, nullptr, d_mask, num_heads, Qh, Kh, Vh, Attnh, Yconcat,
                O);
}

// FP32: mha_forward's semantics (the mask gates query rows too). FP16 / BF16:
// the flash route, keys only.
void self_attention_forward(const Tensor& X, const Tensor& Wq, const Tensor& Wk, const Tensor& Wv, const Tensor& Wo,
                            const float* d_mask, int num_heads, Tensor& O) {
    if (X.dtype == Dtype::FP16 || X.dtype == Dtype::BF16) {
        ::brotensor::flash_attention_qkvo_forward(X, nullptr, Wq, nullptr, Wk, nullptr, Wv, nullptr, Wo, nullptr,
                                                  d_mask, num_heads, false, O);
        return;
    }
    ProjSpec s{"self_attention_forward", &X, &X, &Wq, &Wk, &Wv, &Wo};
    s.kmask = s.qmask = d_mask;
    s.H = num_heads;
    s.O = &O;
    proj_attention(s);
}

// Bias[h*T + q, k] = Qv[q, h] . Pk[(T-1-q) + k, h]: per head the full
// product R = Qv_h Pk_h^T (T x (2T-1), one batched GEMM), then the
// Transformer-XL "rel shift" Bias[q, k] = R[q, T-1-q+k], which is a strided
// copy: R's element q (2T-1) + T-1-q + k = (T-1) + q (2T-2) + k.
void rel_pos_bias_xl_forward(const Tensor& Qv, const Tensor& Pk, int num_heads, int head_dim, Tensor& Bias) {
    constexpr const char* op = "rel_pos_bias_xl_forward";
    if (Qv.dtype != Dtype::FP32 || Pk.dtype != Dtype::FP32) fail(op, "Qv and Pk must be FP32");
    const int T = Qv.rows, D = Qv.cols;
    if (num_heads <= 0 || head_dim <= 0 || num_heads * head_dim != D) {
        fail(op, "num_heads*head_dim must equal Qv.cols");
    }
    if (Pk.cols != D || Pk.rows != 2 * T - 1) fail(op, "Pk must be (2*Qv.rows - 1, Qv.cols)");
    ensure_on(Bias, num_heads * T, T, Dtype::FP32, Qv.device);
    if (T == 0) return;
    const int P = 2 * T - 1;
    Tensor R = Tensor::empty_on(Qv.device, num_heads * T, P, Dtype::FP32);
    Gemm g;
    g.op = op;
    g.dev = Qv.device;
    g.a = Qv.data;
    g.b = Pk.data;
    g.c = R.data;
    g.m = T;
    g.n = P;
    g.k = head_dim;
    g.lda = D;
    g.ldb = D;
    g.ldc = P;
    g.batch = num_heads;
    g.sa = head_dim;
    g.sb = head_dim;
    g.sc = static_cast<long long>(T) * P;
    gemm(g);
    for (int h = 0; h < num_heads; ++h) gpu::copy_d2d_strided(R, h * T * P + (T - 1), P - 1, Bias, h * T * T, T, T, T);
}

// T5's self-attention over INT8 (W8A16) weights: the projections on the
// quantised linear (the weight decoded inside the GEMM tiles), the dense path
// with the scale, logit bias and key / query mask in FP16 (scores and softmax
// FP32).
void self_attention_bias_int8w_fp16(const Tensor& X, const Tensor& Wq, const Tensor& sq, const Tensor& Wk,
                                    const Tensor& sk, const Tensor& Wv, const Tensor& sv, const Tensor& Wo,
                                    const Tensor& so, const float* d_mask, const Tensor* attn_bias, int num_heads,
                                    float scale, Tensor& O) {
    constexpr const char* op = "self_attention_bias_int8w_fp16";
    if (X.dtype != Dtype::FP16) fail(op, "X must be FP16");
    const int L = X.rows, D = X.cols, H = num_heads;
    if (H <= 0 || D % H != 0) fail(op, "num_heads must divide D");
    for (const Tensor* w : {&Wq, &Wk, &Wv, &Wo}) {
        if (w->rows != D || w->cols != D || w->dtype != Dtype::INT8) fail(op, "Wq/Wk/Wv/Wo must be INT8 (D, D)");
    }
    for (const Tensor* s : {&sq, &sk, &sv, &so}) {
        if (s->dtype != Dtype::FP32 || s->size() != D) fail(op, "each scale tensor must have D FP32 entries");
    }
    std::uint64_t bias = 0;
    if (present(attn_bias)) {
        if (attn_bias->dtype != Dtype::FP32) fail(op, "attn_bias must be FP32");
        if (attn_bias->size() != static_cast<long long>(H) * L * L) fail(op, "attn_bias must be (num_heads*L, L)");
        bias = addr(attn_bias->data);
    }
    ensure_on(O, L, D, Dtype::FP16, X.device);
    if (L == 0 || D == 0) return;
    const Device dev = X.device;
    Tensor Q = Tensor::empty_on(dev, L, D, Dtype::FP16), K = Tensor::empty_on(dev, L, D, Dtype::FP16),
           V = Tensor::empty_on(dev, L, D, Dtype::FP16), Yc = Tensor::empty_on(dev, L, D, Dtype::FP16);
    ::brotensor::linear_forward_batched_int8w_fp16(Wq, sq, nullptr, X, Q);
    ::brotensor::linear_forward_batched_int8w_fp16(Wk, sk, nullptr, X, K);
    ::brotensor::linear_forward_batched_int8w_fp16(Wv, sv, nullptr, X, V);
    AttnProblem p;
    p.op = op;
    p.dev = dev;
    p.dt = Dtype::FP16;
    p.q = addr(Q.data);
    p.k = addr(K.data);
    p.v = addr(V.data);
    p.o = addr(Yc.data);
    p.mask = addr(d_mask);
    p.lq = p.lk = L;
    p.ldq = p.ldk = p.ldo = D;
    p.hd = D / H;
    p.hq = p.hkv = H;
    DenseExtras x;
    x.scale = scale;
    x.bias = bias;
    x.qmask = addr(d_mask);   // masked query rows are zero, so their O rows are too (no output bias)
    x.mask_ge = true;
    dense_attention(p, x);
    ::brotensor::linear_forward_batched_int8w_fp16(Wo, so, nullptr, Yc, O);
}

// The flash family over INT8 (W8A16) weights: FP16 activations, K, V and O,
// INT8 (out, in) weights with (out) FP32 scales, FP16 biases; every
// projection on the quantised linear, the core flash_attention_forward.
void need_fp16_out(Tensor& t, int rows, int cols, Device dev) { ensure_on(t, rows, cols, Dtype::FP16, dev); }

void flash_attention_project_kv_int8w_fp16(const Tensor& ctx, const Tensor& Wk, const Tensor& sk, const Tensor* bk,
                                           const Tensor& Wv, const Tensor& sv, const Tensor* bv, Tensor& K_out,
                                           Tensor& V_out) {
    constexpr const char* op = "flash_attention_project_kv_int8w_fp16";
    if (ctx.dtype != Dtype::FP16) fail(op, "ctx must be FP16");
    if (Wk.cols != ctx.cols || Wv.rows != Wk.rows || Wv.cols != ctx.cols) fail(op, "Wk/Wv shape mismatch");
    need_fp16_out(K_out, ctx.rows, Wk.rows, ctx.device);
    need_fp16_out(V_out, ctx.rows, Wk.rows, ctx.device);
    if (ctx.rows == 0 || Wk.rows == 0) return;
    ::brotensor::linear_forward_batched_int8w_fp16(Wk, sk, bk, ctx, K_out);
    ::brotensor::linear_forward_batched_int8w_fp16(Wv, sv, bv, ctx, V_out);
}

void flash_attention_q_with_kv_cached_int8w_fp16(const Tensor& X, const Tensor& K, const Tensor& V,
                                                 const Tensor& Wq, const Tensor& sq, const Tensor* bq,
                                                 const Tensor& Wo, const Tensor& so, const Tensor* bo,
                                                 const float* d_mask, int num_heads, bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_q_with_kv_cached_int8w_fp16";
    if (X.dtype != Dtype::FP16 || K.dtype != Dtype::FP16 || V.dtype != Dtype::FP16) fail(op, "X/K/V must be FP16");
    const int D = X.cols;
    if (K.cols != D || V.rows != K.rows || V.cols != D) fail(op, "K/V shape mismatch");
    if (Wq.rows != D || Wq.cols != D || Wo.rows != D || Wo.cols != D) fail(op, "Wq/Wo shape mismatch");
    if (num_heads <= 0 || D % num_heads != 0) fail(op, "num_heads must divide D");
    need_fp16_out(O, X.rows, D, X.device);
    if (X.rows == 0 || K.rows == 0 || D == 0) return;
    Tensor Q = Tensor::empty_on(X.device, X.rows, D, Dtype::FP16), A = Tensor::empty_on(X.device, X.rows, D, Dtype::FP16);
    ::brotensor::linear_forward_batched_int8w_fp16(Wq, sq, bq, X, Q);
    ::brotensor::flash_attention_forward(Q, K, V, d_mask, num_heads, causal, A);
    ::brotensor::linear_forward_batched_int8w_fp16(Wo, so, bo, A, O);
}

void flash_attention_qkvo_int8w_fp16(const Tensor& X, const Tensor* Ctx, const Tensor& Wq, const Tensor& sq,
                                     const Tensor* bq, const Tensor& Wk, const Tensor& sk, const Tensor* bk,
                                     const Tensor& Wv, const Tensor& sv, const Tensor* bv, const Tensor& Wo,
                                     const Tensor& so, const Tensor* bo, const float* d_mask, int num_heads,
                                     bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_qkvo_int8w_fp16";
    if (X.dtype != Dtype::FP16) fail(op, "X must be FP16");
    if (Ctx && Ctx->dtype != Dtype::FP16) fail(op, "Ctx must be FP16");
    const Tensor& kv = Ctx ? *Ctx : X;
    const int D = X.cols;
    if (Wq.rows != D || Wq.cols != D || Wk.rows != D || Wk.cols != kv.cols || Wv.rows != D || Wv.cols != kv.cols ||
        Wo.rows != D || Wo.cols != D) {
        fail(op, "shape mismatch");
    }
    if (num_heads <= 0 || D % num_heads != 0) fail(op, "num_heads must divide D");
    need_fp16_out(O, X.rows, D, X.device);
    if (X.rows == 0 || kv.rows == 0 || D == 0) return;
    Tensor Kp, Vp;
    gpu::flash_attention_project_kv_int8w_fp16(kv, Wk, sk, bk, Wv, sv, bv, Kp, Vp);
    gpu::flash_attention_q_with_kv_cached_int8w_fp16(X, Kp, Vp, Wq, sq, bq, Wo, so, bo, d_mask, num_heads, causal, O);
}

// ─── SAM attention ─────────────────────────────────────────────────────────
//
// Per unit (the whole grid, or one window of the padded grid gathered by
// rows), Q / K / V = X W^T + b in X's dtype, Bh = Q_h rel_pos_h^T and Bw =
// Q_h rel_pos_w^T (FP32, one batched GEMM over the heads each), then the dense
// path with MirKind::AttnSoftmax adding Bh[q, qh - kh + gh - 1] +
// Bw[q, qw - kw + gw - 1] to the scaled scores (the (L, L) bias is never
// formed), O = Yc Wo^T + bo.

const void* opt(const Tensor* t) { return present(t) ? t->data : nullptr; }

// Y (rows, D) in dt = A (rows, D) W^T + b.
void project(const char* op, Device dev, const void* a, int rows, const Tensor& W, const void* b, void* y, Dtype dt) {
    Gemm g;
    g.op = op;
    g.dev = dev;
    g.a = a;
    g.b = W.data;
    g.c = y;
    g.bias = b;
    g.da = g.db = g.dc = dt;
    g.m = rows;
    g.n = W.rows;
    g.k = W.cols;
    g.lda = W.cols;
    g.ldb = W.cols;
    g.ldc = W.rows;
    gemm(g);
}

void sam_attention(const char* op, const Tensor& X, const Tensor& Wq, const Tensor* bq, const Tensor& Wk,
                   const Tensor* bk, const Tensor& Wv, const Tensor* bv, const Tensor& Wo, const Tensor* bo,
                   const Tensor& rel_h, const Tensor& rel_w, int H, int grid_h, int grid_w, int window, float scale,
                   Tensor& O) {
    auto need = [op](bool ok, const char* what) {
        if (!ok) fail(op, what);
    };
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    for (const Tensor* t : {&Wq, &Wk, &Wv, &Wo, &rel_h, &rel_w}) {
        need(t->dtype == dt, "Wq/Wk/Wv/Wo/rel_pos_h/rel_pos_w dtype must match X");
    }
    const int L = X.rows, D = X.cols;
    need(H > 0 && D % H == 0, "num_heads must divide D");
    need(grid_h > 0 && grid_w > 0 && grid_h * grid_w == L, "grid_h*grid_w must equal X.rows");
    for (const Tensor* t : {&Wq, &Wk, &Wv, &Wo}) need(t->rows == D && t->cols == D, "Wq/Wk/Wv/Wo must be (D, D)");
    const int dh = D / H;
    const int gh = window > 0 ? window : grid_h, gw = window > 0 ? window : grid_w;
    need(rel_h.rows == 2 * gh - 1 && rel_h.cols == dh,
         window > 0 ? "rel_pos_h must be (2*window-1, head_dim)" : "rel_pos_h must be (2*grid_h-1, head_dim)");
    need(rel_w.rows == 2 * gw - 1 && rel_w.cols == dh,
         window > 0 ? "rel_pos_w must be (2*window-1, head_dim)" : "rel_pos_w must be (2*grid_w-1, head_dim)");
    for (const Tensor* b : {bq, bk, bv, bo}) {
        if (opt(b)) need(b->dtype == dt && b->size() == D, "biases must have D entries of X's dtype");
    }
    ensure_on(O, L, D, dt, X.device);
    if (L == 0 || D == 0) return;
    need(gh <= 0xffff && gw <= 0xffff, "grid too large");

    const Device dev = X.device;
    const std::uint64_t es = dt == Dtype::FP32 ? 4u : 2u;

    // Units: the grid, or the windows of the zero-padded grid as row gathers
    // from X with one zero row appended (index L).
    int U = 1;
    const int Lu = gh * gw;
    Tensor Xw, back;
    if (window > 0) {
        const int nwh = (grid_h + window - 1) / window, nww = (grid_w + window - 1) / window;
        U = nwh * nww;
        std::vector<std::int32_t> fwd(static_cast<std::size_t>(U) * Lu), inv(static_cast<std::size_t>(L));
        for (int a = 0; a < nwh; ++a) {
            for (int b = 0; b < nww; ++b) {
                for (int lh = 0; lh < window; ++lh) {
                    for (int lw = 0; lw < window; ++lw) {
                        const int h = a * window + lh, w = b * window + lw;
                        const int r = (a * nww + b) * Lu + lh * window + lw;
                        const bool in = h < grid_h && w < grid_w;
                        fwd[static_cast<std::size_t>(r)] = in ? h * grid_w + w : L;
                        if (in) inv[static_cast<std::size_t>(h * grid_w + w)] = r;
                    }
                }
            }
        }
        Tensor Xp = Tensor::zeros_on(dev, L + 1, D, dt);
        gpu::copy_d2d(X, 0, Xp, 0, L * D);
        const Tensor fi = Tensor::from_raw_bytes_on(dev, fwd.data(), U * Lu, 1, Dtype::INT32,
                                                    fwd.size() * sizeof(std::int32_t));
        back = Tensor::from_raw_bytes_on(dev, inv.data(), L, 1, Dtype::INT32, inv.size() * sizeof(std::int32_t));
        Xw = Tensor::empty_on(dev, U * Lu, D, dt);
        gpu::gather_rows(Xp, fi, Xw);
    }
    const Tensor& Xu = window > 0 ? Xw : X;
    const int R = U * Lu;

    Tensor Q = Tensor::empty_on(dev, R, D, dt), K = Tensor::empty_on(dev, R, D, dt),
           V = Tensor::empty_on(dev, R, D, dt);
    project(op, dev, Xu.data, R, Wq, opt(bq), Q.data, dt);
    project(op, dev, Xu.data, R, Wk, opt(bk), K.data, dt);
    project(op, dev, Xu.data, R, Wv, opt(bv), V.data, dt);

    // Bh (U, H, Lu, 2 gh - 1) and Bw likewise, FP32, from the unscaled Q.
    const int ph = 2 * gh - 1, pw = 2 * gw - 1;
    Tensor Bh = Tensor::empty_on(dev, U * H * Lu, ph, Dtype::FP32);
    Tensor Bw = Tensor::empty_on(dev, U * H * Lu, pw, Dtype::FP32);
    Tensor Yc = Tensor::empty_on(dev, R, D, dt);
    for (int u = 0; u < U; ++u) {
        const std::uint64_t qu = addr(Q.data) + std::uint64_t(u) * Lu * D * es;
        for (int axis = 0; axis < 2; ++axis) {
            const int P = axis == 0 ? ph : pw;
            Gemm g;
            g.op = op;
            g.dev = dev;
            g.a = ptr(qu);
            g.b = axis == 0 ? rel_h.data : rel_w.data;
            g.c = ptr(addr(axis == 0 ? Bh.data : Bw.data) + std::uint64_t(u) * H * Lu * P * 4u);
            g.da = g.db = dt;
            g.dc = Dtype::FP32;
            g.m = Lu;
            g.n = P;
            g.k = dh;
            g.lda = D;
            g.ldb = dh;
            g.ldc = P;
            g.batch = H;
            g.sa = dh;
            g.sb = 0;
            g.sc = static_cast<long long>(Lu) * P;
            gemm(g);
        }
        AttnProblem p;
        p.op = op;
        p.dev = dev;
        p.dt = dt;
        const std::uint64_t off = std::uint64_t(u) * Lu * D * es;
        p.q = qu;
        p.k = addr(K.data) + off;
        p.v = addr(V.data) + off;
        p.o = addr(Yc.data) + off;
        p.lq = p.lk = Lu;
        p.ldq = p.ldk = p.ldo = D;
        p.hd = dh;
        p.hq = p.hkv = H;
        DenseExtras x;
        x.scale = scale;
        x.rel_h = addr(Bh.data) + std::uint64_t(u) * H * Lu * ph * 4u;
        x.rel_w = addr(Bw.data) + std::uint64_t(u) * H * Lu * pw * 4u;
        x.grid_h = gh;
        x.grid_w = gw;
        dense_attention(p, x);
    }

    if (window > 0) {
        Tensor Ow = Tensor::empty_on(dev, R, D, dt);
        project(op, dev, Yc.data, R, Wo, opt(bo), Ow.data, dt);
        gpu::gather_rows(Ow, back, O);
    } else {
        project(op, dev, Yc.data, R, Wo, opt(bo), O.data, dt);
    }
}

void self_attention_decomposed_rel_pos_forward(const Tensor& X, const Tensor& Wq, const Tensor* bq, const Tensor& Wk,
                                               const Tensor* bk, const Tensor& Wv, const Tensor* bv, const Tensor& Wo,
                                               const Tensor* bo, const Tensor& rel_pos_h, const Tensor& rel_pos_w,
                                               int num_heads, int grid_h, int grid_w, float scale, Tensor& O) {
    sam_attention("self_attention_decomposed_rel_pos_forward", X, Wq, bq, Wk, bk, Wv, bv, Wo, bo, rel_pos_h,
                  rel_pos_w, num_heads, grid_h, grid_w, 0, scale, O);
}

void self_attention_decomposed_rel_pos_windowed_forward(const Tensor& X, const Tensor& Wq, const Tensor* bq,
                                                        const Tensor& Wk, const Tensor* bk, const Tensor& Wv,
                                                        const Tensor* bv, const Tensor& Wo, const Tensor* bo,
                                                        const Tensor& rel_pos_h, const Tensor& rel_pos_w,
                                                        int num_heads, int grid_h, int grid_w, int window,
                                                        float scale, Tensor& O) {
    const char* op = "self_attention_decomposed_rel_pos_windowed_forward";
    if (window <= 0) fail(op, "window must be >= 1");
    sam_attention(op, X, Wq, bq, Wk, bk, Wv, bv, Wo, bo, rel_pos_h, rel_pos_w, num_heads, grid_h, grid_w, window,
                  scale, O);
}

}  // namespace

void fill_vtable_attention_dense(detail::OpsVTable& v) {
    fill(v.self_attention_bias_int8w_fp16, &self_attention_bias_int8w_fp16);
    fill(v.flash_attention_project_kv_int8w_fp16, &flash_attention_project_kv_int8w_fp16);
    fill(v.flash_attention_q_with_kv_cached_int8w_fp16, &flash_attention_q_with_kv_cached_int8w_fp16);
    fill(v.flash_attention_qkvo_int8w_fp16, &flash_attention_qkvo_int8w_fp16);
    fill(v.self_attention_decomposed_rel_pos_forward, &self_attention_decomposed_rel_pos_forward);
    fill(v.self_attention_decomposed_rel_pos_windowed_forward, &self_attention_decomposed_rel_pos_windowed_forward);
    fill(v.self_attention_bias_forward, &self_attention_bias_forward);
    fill(v.cross_attention_forward, &cross_attention_forward);
    fill(v.cross_attention_forward_with_attn, &cross_attention_forward_with_attn);
    fill(v.mha_forward, &mha_forward);
    fill(v.attention_forward, &attention_forward);
    fill(v.cross_attention_forward_train, &cross_attention_forward_train);
    fill(v.self_attention_forward_train, &self_attention_forward_train);
    fill(v.self_attention_forward, &self_attention_forward);
    fill(v.rel_pos_bias_xl_forward, &rel_pos_bias_xl_forward);
}

}  // namespace brotensor::gpu
