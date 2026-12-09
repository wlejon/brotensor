// The flash-attention backwards on every GPU backend, over the backend's
// registered flash backward (gpu::flash_backward, attention.h):
// flash_attention_backward, _varlen_backward, _packed_qkv_backward and the
// projection-fused flash_attention_qkvo_backward.
//
// Q, K, V and dO share one dtype (FP32 / FP16 / BF16); dQ / dK / dV are
// resized to it and OVERWRITTEN; scale 1 / sqrt(head_dim); a key mask is
// valid where > 0.5; causal needs Lq == Lk. Device tables are not read back.
// Heads wider than the flash kernels take (256) run non-causal attention on
// the dense recompute below. flash_attention_qkvo_backward composes the
// projections (dX / dCtx overwritten, dW* / db* accumulated) around the core.

#include "attention.h"
#include "common.h"
#include "ops.h"

#include <brotensor/detail/dispatch.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

constexpr int kFlashMaxHd = 256;

std::uint32_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }

void ensure_out(Tensor& t, int rows, int cols, Dtype dt, Device dev) {
    if (t.data == nullptr) t.device = dev;
    ensure(t, rows, cols, dt);
}

void zero_if(Tensor& t) {
    if (t.size() > 0) t.zero();
}

void need_same(const char* op, Dtype dt, std::initializer_list<const Tensor*> ts) {
    require_fp(dt, op);
    for (const Tensor* t : ts)
        if (t->dtype != dt) fail(op, "Q, K, V and dO must share one dtype");
}

void* ptr(std::uint64_t a) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)); }

// C = op(A) op(B)^T in FP32 at element offsets into contiguous FP32 tensors.
void gemm_f32(Device dev, const char* op, const Tensor& A, std::size_t ao, int lda, bool ta, const Tensor& B,
              std::size_t bo, int ldb, bool nb, const Tensor& C, std::size_t co, int ldc, int m, int n, int k,
              bool accumulate) {
    Gemm g;
    g.op = op;
    g.dev = dev;
    g.a = static_cast<const float*>(A.data) + ao;
    g.b = static_cast<const float*>(B.data) + bo;
    g.c = static_cast<float*>(C.data) + co;
    g.m = m; g.n = n; g.k = k;
    g.lda = lda; g.ldb = ldb; g.ldc = ldc;
    g.ta = ta;
    g.nb = nb;
    g.epi = accumulate ? EPI_ACCUM : EPI_STORE;
    gemm(g);
}

// Non-causal attention over heads wider than the flash kernels: per head and
// per block of query rows, S = Q K^T, P = softmax, dP = dO V^T, dV += P^T dO,
// dS = P (dP - rowsum(P dP)), dQ = dS K, dK += dS^T Q, all FP32.
void backward_wide(const Tensor& Q_, const Tensor& K_, const Tensor& V_, const Tensor& dO_, const float* d_mask,
                   int num_heads, int hd, Tensor& dQ_, Tensor& dK_, Tensor& dV_) {
    constexpr const char* op = "flash_attention_backward";
    const Device dev = Q_.device;
    Tensor q, k, v, g, dq, dk, dv;
    const Tensor *Q = &Q_, *K = &K_, *V = &V_, *dO = &dO_;
    Tensor *dQ = &dQ_, *dK = &dK_, *dV = &dV_;
    if (Q_.dtype != Dtype::FP32) {
        for (Tensor* t : {&q, &k, &v, &g}) t->device = dev;
        gpu::cast(Q_, q, Dtype::FP32);
        gpu::cast(K_, k, Dtype::FP32);
        gpu::cast(V_, v, Dtype::FP32);
        gpu::cast(dO_, g, Dtype::FP32);
        dq = Tensor::empty_on(dev, Q_.rows, Q_.cols, Dtype::FP32);
        dk = Tensor::empty_on(dev, K_.rows, K_.cols, Dtype::FP32);
        dv = Tensor::empty_on(dev, V_.rows, V_.cols, Dtype::FP32);
        Q = &q; K = &k; V = &v; dO = &g; dQ = &dq; dK = &dk; dV = &dv;
    }
    const int Lq = Q->rows, Lk = K->rows, D = Q->cols;
    constexpr std::size_t kScratchBytes = std::size_t(256) << 20;
    const int chunk =
        std::max(1, std::min(Lq, static_cast<int>(kScratchBytes / (2 * sizeof(float) * std::size_t(Lk)))));
    const Tensor P = Tensor::empty_on(dev, chunk, Lk, Dtype::FP32);
    const Tensor dP = Tensor::empty_on(dev, chunk, Lk, Dtype::FP32);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const MirKey ks{MirKind::AttnSoftmax, 0u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32,
                    static_cast<std::uint8_t>(d_mask ? 1u : 0u)};
    const MirKey kb{MirKind::AttnBwd, 0u, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, 0u};
    for (int h = 0; h < num_heads; ++h) {
        const std::size_t c0 = static_cast<std::size_t>(h) * hd;
        for (int q0 = 0; q0 < Lq; q0 += chunk) {
            const int rows = std::min(chunk, Lq - q0);
            const std::size_t qe = static_cast<std::size_t>(q0) * D + c0;
            const bool acc = q0 != 0;
            const std::uint32_t gx = static_cast<std::uint32_t>(std::clamp(rows, 1, 65535));
            gemm_f32(dev, op, *Q, qe, D, false, *K, c0, D, false, P, 0, Lk, rows, Lk, hd, false);
            launch_args(launch_1d(op, dev, ks, gx), {P.data, P.data, nullptr, d_mask, nullptr},
                        {rows, Lk, rows, 0, Lk, Lk, 0, 0}, {scale});
            gemm_f32(dev, op, *dO, qe, D, false, *V, c0, D, false, dP, 0, Lk, rows, Lk, hd, false);
            gemm_f32(dev, op, P, 0, Lk, true, *dO, qe, D, true, *dV, c0, D, Lk, hd, rows, acc);
            launch_args(launch_1d(op, dev, kb, gx), {P.data, dP.data, nullptr, nullptr}, {rows, rows, Lk}, {scale});
            gemm_f32(dev, op, dP, 0, Lk, false, *K, c0, D, true, *dQ, qe, D, rows, hd, Lk, false);
            gemm_f32(dev, op, dP, 0, Lk, true, *Q, qe, D, true, *dK, c0, D, Lk, hd, rows, acc);
        }
    }
    if (dQ != &dQ_) {
        gpu::cast(dq, dQ_, dQ_.dtype);
        gpu::cast(dk, dK_, dK_.dtype);
        gpu::cast(dv, dV_, dV_.dtype);
    }
}

}  // namespace

void flash_attention_backward(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& /*O*/,
                              const Tensor& dO, const float* d_mask, int num_heads, bool causal, Tensor& dQ,
                              Tensor& dK, Tensor& dV) {
    constexpr const char* op = "flash_attention_backward";
    const Dtype dt = Q.dtype;
    need_same(op, dt, {&K, &V, &dO});
    const int Lq = Q.rows, Lk = K.rows, D = Q.cols;
    if (K.cols != D || V.cols != D || V.rows != Lk) fail(op, "Q/K/V shape mismatch");
    if (dO.rows != Lq || dO.cols != D) fail(op, "dO shape mismatch");
    if (num_heads <= 0 || D % num_heads != 0) fail(op, "num_heads must divide D");
    if (causal && Lq != Lk) fail(op, "causal requires Lq == Lk");
    ensure_out(dQ, Lq, D, dt, Q.device);
    ensure_out(dK, Lk, D, dt, Q.device);
    ensure_out(dV, Lk, D, dt, Q.device);
    if (Lq == 0 || Lk == 0 || D == 0) {
        zero_if(dQ);
        zero_if(dK);
        zero_if(dV);
        return;
    }
    const int hd = D / num_heads;
    if (!causal && hd > kFlashMaxHd) return backward_wide(Q, K, V, dO, d_mask, num_heads, hd, dQ, dK, dV);
    FlashBwd p;
    p.op = op;
    p.dev = Q.device;
    p.dt = dt;
    p.q = addr(Q.data); p.k = addr(K.data); p.v = addr(V.data); p.g = addr(dO.data);
    p.dq = addr(dQ.data); p.dk = addr(dK.data); p.dv = addr(dV.data);
    p.mask = addr(d_mask);
    p.lq = Lq; p.lk = Lk;
    p.ldq = p.ldk = p.ldg = p.ldq_out = p.ldk_out = D;
    p.heads = num_heads;
    p.hd = hd;
    p.causal = causal;
    flash_backward(p);
}

void flash_attention_varlen_backward(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& /*O*/,
                                     const Tensor& dO, const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
                                     int batch_size, int max_seqlen_q, int max_seqlen_k, int num_heads, int head_dim,
                                     bool causal, Tensor& dQ, Tensor& dK, Tensor& dV) {
    constexpr const char* op = "flash_attention_varlen_backward";
    const Dtype dt = Q.dtype;
    need_same(op, dt, {&K, &V, &dO});
    const int D = num_heads * head_dim;
    if (num_heads <= 0 || head_dim <= 0) fail(op, "num_heads/head_dim must be positive");
    if (Q.cols != D || K.cols != D || V.cols != D || V.rows != K.rows) fail(op, "shape mismatch");
    if (dO.rows != Q.rows || dO.cols != D) fail(op, "dO shape mismatch");
    if (batch_size < 0) fail(op, "batch_size must be non-negative");
    if (batch_size > 0 && (!cu_seqlens_q || !cu_seqlens_k)) fail(op, "cu_seqlens_q/k required when batch_size > 0");
    if (max_seqlen_q < 0 || max_seqlen_k < 0) fail(op, "max_seqlen_q/k must be non-negative");
    ensure_out(dQ, Q.rows, D, dt, Q.device);
    ensure_out(dK, K.rows, D, dt, Q.device);
    ensure_out(dV, K.rows, D, dt, Q.device);
    // Rows outside any sequence (or of a sequence without keys / queries)
    // come out zero.
    zero_if(dQ);
    zero_if(dK);
    zero_if(dV);
    if (batch_size == 0 || Q.rows == 0 || K.rows == 0) return;
    FlashBwd p;
    p.op = op;
    p.dev = Q.device;
    p.dt = dt;
    p.q = addr(Q.data); p.k = addr(K.data); p.v = addr(V.data); p.g = addr(dO.data);
    p.dq = addr(dQ.data); p.dk = addr(dK.data); p.dv = addr(dV.data);
    p.aux = addr(cu_seqlens_q);
    p.aux2 = addr(cu_seqlens_k);
    p.nseq = batch_size;
    p.mode = FA_MODE_VARLEN;
    p.lq = Q.rows; p.lk = K.rows;
    p.ldq = p.ldk = p.ldg = p.ldq_out = p.ldk_out = D;
    p.heads = num_heads;
    p.hd = head_dim;
    p.causal = causal;
    flash_backward(p);
}

void flash_attention_packed_qkv_backward(const Tensor& QKV, const Tensor& dO, const Tensor& seq_bounds,
                                         int num_heads, int window, Tensor& dQKV) {
    constexpr const char* op = "flash_attention_packed_qkv_backward";
    const Dtype dt = QKV.dtype;
    require_fp(dt, op);
    if (dO.dtype != dt) fail(op, "dO must share QKV's dtype");
    if (seq_bounds.dtype != Dtype::INT32) fail(op, "seq_bounds must be INT32");
    if (num_heads <= 0 || QKV.cols % (3 * num_heads) != 0) fail(op, "QKV.cols must be 3 * num_heads * head_dim");
    const int L = QKV.rows, D = QKV.cols / 3;
    if (seq_bounds.rows != L || seq_bounds.cols != 2) fail(op, "seq_bounds must be (L, 2)");
    if (dO.rows != L || dO.cols != D) fail(op, "dO must be (L, num_heads*head_dim)");
    ensure_out(dQKV, L, 3 * D, dt, QKV.device);
    if (L == 0 || D == 0) return;
    const std::uint64_t es = esize(dt);
    const std::uint64_t base = addr(QKV.data), gbase = addr(dQKV.data);
    FlashBwd p;
    p.op = op;
    p.dev = QKV.device;
    p.dt = dt;
    p.q = base; p.k = base + D * es; p.v = base + 2ull * D * es; p.g = addr(dO.data);
    p.dq = gbase; p.dk = gbase + D * es; p.dv = gbase + 2ull * D * es;
    p.aux = addr(seq_bounds.data);
    p.mode = FA_MODE_PACKED;
    p.window = window > 0 ? window : 0;
    p.lq = p.lk = L;
    p.ldq = p.ldk = p.ldq_out = p.ldk_out = 3 * D;
    p.ldg = D;
    p.heads = num_heads;
    p.hd = D / num_heads;
    flash_backward(p);
}

void flash_attention_qkvo_backward(const Tensor& X, const Tensor* Ctx, const Tensor& Wq, const Tensor* bq,
                                   const Tensor& Wk, const Tensor* bk, const Tensor& Wv, const Tensor* bv,
                                   const Tensor& Wo, const Tensor* bo, const float* d_mask, int num_heads, bool causal,
                                   const Tensor& dO, Tensor& dX, Tensor* dCtx, Tensor& dWq, Tensor* dbq, Tensor& dWk,
                                   Tensor* dbk, Tensor& dWv, Tensor* dbv, Tensor& dWo, Tensor* dbo) {
    constexpr const char* op = "flash_attention_qkvo_backward";
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    const bool self_attn = Ctx == nullptr;
    if (self_attn && dCtx) fail(op, "dCtx must be null when Ctx is null");
    if (!self_attn && !dCtx) fail(op, "dCtx must be non-null when Ctx is non-null");
    if (!bq != !dbq || !bk != !dbk || !bv != !dbv || !bo != !dbo) fail(op, "bias/grad-bias presence mismatch");
    for (const Tensor* t : {&dO, &Wq, &Wk, &Wv, &Wo})
        if (t->dtype != dt) fail(op, "all tensors must share dtype");
    if (Ctx && Ctx->dtype != dt) fail(op, "Ctx dtype must match X");
    const Tensor& kv = self_attn ? X : *Ctx;
    const int Lq = X.rows, D = X.cols, Lk = kv.rows, Dc = kv.cols;
    if (Wq.rows != D || Wq.cols != D || Wk.rows != D || Wk.cols != Dc || Wv.rows != D || Wv.cols != Dc ||
        Wo.rows != D || Wo.cols != D) {
        fail(op, "shape mismatch");
    }
    if (dO.rows != Lq || dO.cols != D) fail(op, "dO shape mismatch");
    if (num_heads <= 0 || D % num_heads != 0) fail(op, "num_heads must divide D");
    if (causal && Lq != Lk) fail(op, "causal requires Lq == Lk");
    ensure_out(dX, Lq, D, dt, X.device);
    if (!self_attn) {
        ensure_out(*dCtx, Lk, Dc, dt, X.device);
        zero_if(*dCtx);
    }
    zero_if(dX);
    if (Lq == 0 || Lk == 0 || D == 0) return;
    const Device dev = X.device;
    auto tmp = [&](int r, int c) { return Tensor::empty_on(dev, r, c, dt); };

    // 1-2. Recompute the projections and the attention output.
    Tensor Q = tmp(Lq, D), K = tmp(Lk, D), V = tmp(Lk, D), A = tmp(Lq, D);
    gpu::linear_forward_batched_ex(Wq, bq, X, 0, 0, nullptr, Q);
    gpu::linear_forward_batched_ex(Wk, bk, kv, 0, 0, nullptr, K);
    gpu::linear_forward_batched_ex(Wv, bv, kv, 0, 0, nullptr, V);
    gpu::flash_attention_forward(Q, K, V, d_mask, num_heads, causal, A);

    // 3. Wo: dA = dO Wo, dWo += dO^T A, dbo += colsum(dO).
    auto lin_back = [&](const Tensor& W, const Tensor& In, const Tensor& dOut, Tensor& dIn, Tensor& dW, Tensor* db) {
        Tensor scratch;
        if (!db) {
            scratch = Tensor::zeros_on(dev, W.rows, 1, dt);
            db = &scratch;
        }
        gpu::linear_backward_batched(W, In, dOut, dIn, dW, *db);
    };
    Tensor dA = tmp(Lq, D);
    lin_back(Wo, A, dO, dA, dWo, dbo);

    // 4. The attention core.
    Tensor dQ = tmp(Lq, D), dK = tmp(Lk, D), dV = tmp(Lk, D);
    gpu::flash_attention_backward(Q, K, V, A, dA, d_mask, num_heads, causal, dQ, dK, dV);

    // 5. Q / K / V projections; dX (and dCtx) collect the input gradients.
    Tensor gq = tmp(Lq, D), gk = tmp(Lk, Dc), gv = tmp(Lk, Dc);
    lin_back(Wq, X, dQ, gq, dWq, dbq);
    lin_back(Wk, kv, dK, gk, dWk, dbk);
    lin_back(Wv, kv, dV, gv, dWv, dbv);
    gpu::add_inplace(dX, gq);
    Tensor& dkv = self_attn ? dX : *dCtx;
    gpu::add_inplace(dkv, gk);
    gpu::add_inplace(dkv, gv);
}

void fill_vtable_attention_flash_bwd(detail::OpsVTable& v) {
    fill(v.flash_attention_backward, &gpu::flash_attention_backward);
    fill(v.flash_attention_varlen_backward, &gpu::flash_attention_varlen_backward);
    fill(v.flash_attention_packed_qkv_backward, &gpu::flash_attention_packed_qkv_backward);
    fill(v.flash_attention_qkvo_backward, &gpu::flash_attention_qkvo_backward);
}

}  // namespace brotensor::gpu
