// The flash-attention forwards on every GPU backend, over the backend's
// registered flash kernel (gpu::flash, attention.h): flash_attention_forward,
// _gqa_forward, _windowed_forward, _varlen_forward, _packed_qkv_forward, the
// KV-cache decode (kv_cache_append, flash_attention_decode, _decode_masked,
// _decode_len) and the projection-fused flash_attention_project_kv,
// _q_with_kv_cached_forward and _qkvo_forward over the shared linear.
//
// Q, K, V and O share one dtype (FP32 / FP16 / BF16); scale 1 / sqrt(head_dim);
// a key mask is valid where > 0.5; O is resized to Q's shape and dtype.
// Device-resident tables (cu_seqlens, seq_bounds, the decode length) are not
// read back: the kernels clamp them, so a malformed table gives wrong rows,
// never a fault. Rows without a key come out zero.

#include "attention.h"
#include "common.h"
#include "ops.h"

#include <brotensor/detail/dispatch.h>

namespace brotensor::gpu {

namespace {

std::uint32_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }

void need_qkv(const Tensor& Q, const Tensor& K, const Tensor& V, const char* op) {
    require_fp(Q.dtype, op);
    if (K.dtype != Q.dtype || V.dtype != Q.dtype) fail(op, "Q, K, V dtype must match");
}

void ensure_out(Tensor& O, int rows, int cols, Dtype dt, Device dev) {
    if (O.data == nullptr) O.device = dev;
    ensure(O, rows, cols, dt);
}

AttnProblem base(const char* op, const Tensor& Q, const Tensor& K, const Tensor& V, Tensor& O, int hq, int hkv) {
    AttnProblem p;
    p.op = op;
    p.dev = Q.device;
    p.dt = Q.dtype;
    p.q = addr(Q.data); p.k = addr(K.data); p.v = addr(V.data); p.o = addr(O.data);
    p.lq = Q.rows;
    p.lk = K.rows;
    p.ldq = Q.cols; p.ldk = K.cols; p.ldo = O.cols;
    p.hq = hq;
    p.hkv = hkv;
    p.hd = Q.cols / hq;
    return p;
}

// Validates a (Q, K, V) head layout: Dq = hq * hd, Dkv = hkv * hd. Returns hkv.
int kv_heads(const Tensor& Q, const Tensor& K, const Tensor& V, int hq, const char* op) {
    if (hq <= 0 || Q.cols % hq != 0) fail(op, "num_heads must divide Q.cols");
    const int hd = Q.cols / hq;
    if (V.cols != K.cols || V.rows != K.rows) fail(op, "shape mismatch");
    if (hd == 0 || K.cols == 0 || K.cols % hd != 0) fail(op, "K/V width must be a head_dim multiple");
    const int hkv = K.cols / hd;
    if (hq % hkv != 0) fail(op, "num_heads must be a multiple of the KV heads");
    return hkv;
}

void zero_rows(Tensor& O) {
    if (O.size() > 0) O.zero();
}

void check_decode_heads(const Tensor& Q, const Tensor& K, const Tensor& V, int hq, int hkv, const char* op) {
    need_qkv(Q, K, V, op);
    if (V.cols != K.cols) fail(op, "K_cache.cols != V_cache.cols");
    if (hq <= 0 || hkv <= 0) fail(op, "num_q_heads / num_kv_heads must be positive");
    if (hq % hkv != 0) fail(op, "num_kv_heads must divide num_q_heads");
    if (Q.cols % hq != 0 || K.cols % hkv != 0) fail(op, "head_dim does not divide cols cleanly");
    if (K.cols / hkv != Q.cols / hq) fail(op, "head_dim mismatch between Q and K/V");
}

Tensor project(const Tensor& X, const Tensor& W, const Tensor* b) {
    Tensor Y = Tensor::empty_on(X.device, X.rows, W.rows, X.dtype);
    gpu::linear_forward_batched_ex(W, b, X, 0, 0, nullptr, Y);
    return Y;
}

}  // namespace

void flash_attention_windowed_forward(const Tensor& Q, const Tensor& K, const Tensor& V, const float* d_mask,
                                      int num_heads, int window, Tensor& O, bool causal) {
    constexpr const char* op = "flash_attention_windowed_forward";
    need_qkv(Q, K, V, op);
    const int hkv = kv_heads(Q, K, V, num_heads, op);
    if ((causal || window > 0) && K.rows < Q.rows) fail(op, "causal / windowed attention requires Lk >= Lq");
    ensure_out(O, Q.rows, Q.cols, Q.dtype, Q.device);
    if (Q.rows == 0 || Q.cols == 0) return;
    if (K.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K, V, O, num_heads, hkv);
    p.mask = addr(d_mask);
    p.causal = causal;
    p.window = window;
    p.q_offset = K.rows - Q.rows;
    flash(p);
}

void flash_attention_forward(const Tensor& Q, const Tensor& K, const Tensor& V, const float* d_mask, int num_heads,
                             bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_forward";
    need_qkv(Q, K, V, op);
    if (K.cols != Q.cols) fail(op, "shape mismatch");
    kv_heads(Q, K, V, num_heads, op);
    if (causal && Q.rows != K.rows) fail(op, "causal requires Lq == Lk");
    ensure_out(O, Q.rows, Q.cols, Q.dtype, Q.device);
    if (Q.rows == 0 || Q.cols == 0) return;
    if (K.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K, V, O, num_heads, num_heads);
    p.mask = addr(d_mask);
    p.causal = causal;
    flash(p);
}

void flash_attention_gqa_forward(const Tensor& Q, const Tensor& K, const Tensor& V, const float* d_mask,
                                 int num_q_heads, int num_kv_heads, bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_gqa_forward";
    need_qkv(Q, K, V, op);
    if (num_q_heads <= 0 || num_kv_heads <= 0) fail(op, "head counts must be positive");
    const int hkv = kv_heads(Q, K, V, num_q_heads, op);
    if (hkv != num_kv_heads) fail(op, "K/V width must be num_kv_heads * head_dim");
    if (causal && Q.rows != K.rows) fail(op, "causal requires Lq == Lk");
    ensure_out(O, Q.rows, Q.cols, Q.dtype, Q.device);
    if (Q.rows == 0 || Q.cols == 0) return;
    if (K.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K, V, O, num_q_heads, num_kv_heads);
    p.mask = addr(d_mask);
    p.causal = causal;
    flash(p);
}

void flash_attention_varlen_forward(const Tensor& Q, const Tensor& K, const Tensor& V, const int32_t* cu_seqlens_q,
                                    const int32_t* cu_seqlens_k, int batch_size, int max_seqlen_q, int max_seqlen_k,
                                    int num_heads, int head_dim, bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_varlen_forward";
    need_qkv(Q, K, V, op);
    if (num_heads <= 0 || head_dim <= 0) fail(op, "num_heads / head_dim must be positive");
    const int D = num_heads * head_dim;
    if (Q.cols != D || K.cols != D || V.cols != D || V.rows != K.rows) fail(op, "shape mismatch");
    if (batch_size < 0) fail(op, "batch_size must be non-negative");
    if (batch_size > 0 && (!cu_seqlens_q || !cu_seqlens_k)) fail(op, "cu_seqlens_q/k required when batch_size > 0");
    if (max_seqlen_q < 0 || max_seqlen_k < 0) fail(op, "max_seqlen_q/k must be non-negative");
    ensure_out(O, Q.rows, D, Q.dtype, Q.device);
    if (Q.rows == 0 || D == 0) return;
    // Rows outside every sequence (and sequences without keys) come out zero.
    if (batch_size == 0 || K.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K, V, O, num_heads, num_heads);
    p.mode = FA_MODE_VARLEN;
    p.aux = addr(cu_seqlens_q);
    p.aux2 = addr(cu_seqlens_k);
    p.nseq = batch_size;
    p.max_lq = max_seqlen_q;
    p.max_lk = max_seqlen_k;
    p.causal = causal;
    flash(p);
}

void flash_attention_packed_qkv_forward(const Tensor& QKV, const Tensor& seq_bounds, int num_heads, int window,
                                        Tensor& O) {
    constexpr const char* op = "flash_attention_packed_qkv_forward";
    require_fp(QKV.dtype, op);
    if (num_heads <= 0 || QKV.cols % (3 * num_heads) != 0) fail(op, "QKV.cols must be 3 * num_heads * head_dim");
    if (seq_bounds.dtype != Dtype::INT32 || seq_bounds.rows != QKV.rows || seq_bounds.cols != 2) {
        fail(op, "seq_bounds must be (L, 2) INT32");
    }
    const int L = QKV.rows, D = QKV.cols / 3;
    ensure_out(O, L, D, QKV.dtype, QKV.device);
    if (L == 0 || D == 0) return;
    const std::uint64_t base_addr = addr(QKV.data);
    const std::uint32_t es = esize(QKV.dtype);
    AttnProblem p;
    p.op = op;
    p.dev = QKV.device;
    p.dt = QKV.dtype;
    p.q = base_addr;
    p.k = base_addr + static_cast<std::uint64_t>(D) * es;
    p.v = base_addr + 2ull * D * es;
    p.o = addr(O.data);
    p.lq = p.lk = L;
    p.ldq = p.ldk = 3 * D;
    p.ldo = D;
    p.hq = p.hkv = num_heads;
    p.hd = D / num_heads;
    p.mode = FA_MODE_PACKED;
    p.aux = addr(seq_bounds.data);
    p.window = window > 0 ? window : 0;
    flash(p);
}

// ─── decode over a KV cache ────────────────────────────────────────────────

void kv_cache_append(const Tensor& K_new, const Tensor& V_new, int cur_len, Tensor& K_cache, Tensor& V_cache) {
    constexpr const char* op = "kv_cache_append";
    require_fp(K_new.dtype, op);
    if (V_new.dtype != K_new.dtype || K_cache.dtype != K_new.dtype || V_cache.dtype != K_new.dtype) {
        fail(op, "all tensors must share one dtype");
    }
    if (K_new.cols != V_new.cols || K_new.cols != K_cache.cols || K_cache.cols != V_cache.cols) {
        fail(op, "column mismatch");
    }
    if (K_new.rows != V_new.rows) fail(op, "K_new/V_new row mismatch");
    if (K_cache.rows != V_cache.rows) fail(op, "K_cache/V_cache row mismatch");
    if (cur_len < 0 || cur_len + K_new.rows > K_cache.rows) fail(op, "cur_len + L_new exceeds cache capacity");
    const std::size_t es = esize(K_new.dtype);
    const std::size_t n = static_cast<std::size_t>(K_new.rows) * K_new.cols * es;
    if (n == 0) return;
    const std::size_t off = static_cast<std::size_t>(cur_len) * K_cache.cols * es;
    copy_bytes(K_new.device, static_cast<char*>(K_cache.data) + off, K_new.data, n);
    copy_bytes(K_new.device, static_cast<char*>(V_cache.data) + off, V_new.data, n);
}

void flash_attention_decode(const Tensor& Q, const Tensor& K_cache, const Tensor& V_cache, int valid_len,
                            int num_q_heads, int num_kv_heads, Tensor& O, float attn_softcap, int window) {
    constexpr const char* op = "flash_attention_decode";
    check_decode_heads(Q, K_cache, V_cache, num_q_heads, num_kv_heads, op);
    if (valid_len < 0 || valid_len > K_cache.rows || valid_len > V_cache.rows) fail(op, "invalid valid_len");
    if (valid_len < Q.rows) fail(op, "valid_len must be >= Lq");
    ensure_out(O, Q.rows, Q.cols, Q.dtype, Q.device);
    if (Q.rows == 0 || Q.cols == 0) return;
    if (valid_len == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K_cache, V_cache, O, num_q_heads, num_kv_heads);
    p.lk = valid_len;
    p.causal = true;
    p.window = window;
    p.q_offset = valid_len - Q.rows;
    p.softcap = attn_softcap;
    flash(p);
}

void flash_attention_decode_masked(const Tensor& Q, const Tensor& K_cache, const Tensor& V_cache, const float* d_mask,
                                   int num_q_heads, int num_kv_heads, Tensor& O, float attn_softcap, int window) {
    constexpr const char* op = "flash_attention_decode_masked";
    check_decode_heads(Q, K_cache, V_cache, num_q_heads, num_kv_heads, op);
    if (!d_mask) fail(op, "d_mask must not be null");
    if (Q.rows != 1) fail(op, "Q must be a single row (L_q == 1)");
    if (V_cache.rows != K_cache.rows) fail(op, "K_cache/V_cache row mismatch");
    ensure_out(O, 1, Q.cols, Q.dtype, Q.device);
    if (Q.cols == 0) return;
    if (K_cache.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K_cache, V_cache, O, num_q_heads, num_kv_heads);
    p.mask = addr(d_mask);
    p.softcap = attn_softcap;
    p.window = window;
    p.maskpos = window > 0;
    p.nan_safe = true;   // masked cache slots may be uninitialised (the CPU skips them too)
    flash(p);
}

// The length lives on the device, so the launch shape depends only on the
// capacity, and no cache row past the length is read.
void flash_attention_decode_len(const Tensor& Q, const Tensor& K_cache, const Tensor& V_cache, const int32_t* d_len,
                                int num_q_heads, int num_kv_heads, Tensor& O) {
    constexpr const char* op = "flash_attention_decode_len";
    check_decode_heads(Q, K_cache, V_cache, num_q_heads, num_kv_heads, op);
    if (!d_len) fail(op, "d_len must not be null");
    if (V_cache.rows != K_cache.rows) fail(op, "K_cache/V_cache row mismatch");
    ensure_out(O, Q.rows, Q.cols, Q.dtype, Q.device);
    if (Q.rows == 0 || Q.cols == 0) return;
    if (K_cache.rows == 0) return zero_rows(O);
    AttnProblem p = base(op, Q, K_cache, V_cache, O, num_q_heads, num_kv_heads);
    p.mode = FA_MODE_LEN;
    p.aux = addr(d_len);
    flash(p);
}

// ─── projection-fused ──────────────────────────────────────────────────────

void flash_attention_project_kv(const Tensor& ctx, const Tensor& Wk, const Tensor* bk, const Tensor& Wv,
                                const Tensor* bv, Tensor& K_out, Tensor& V_out) {
    constexpr const char* op = "flash_attention_project_kv";
    if (Wk.cols != ctx.cols || Wv.rows != Wk.rows || Wv.cols != ctx.cols) fail(op, "Wk/Wv shape mismatch");
    ensure_out(K_out, ctx.rows, Wk.rows, ctx.dtype, ctx.device);
    ensure_out(V_out, ctx.rows, Wk.rows, ctx.dtype, ctx.device);
    if (ctx.rows == 0 || Wk.rows == 0) return;
    gpu::linear_forward_batched_ex(Wk, bk, ctx, 0, 0, nullptr, K_out);
    gpu::linear_forward_batched_ex(Wv, bv, ctx, 0, 0, nullptr, V_out);
}

void flash_attention_q_with_kv_cached_forward(const Tensor& X, const Tensor& K, const Tensor& V, const Tensor& Wq,
                                              const Tensor* bq, const Tensor& Wo, const Tensor* bo,
                                              const float* d_mask, int num_heads, bool causal, Tensor& O) {
    constexpr const char* op = "flash_attention_q_with_kv_cached_forward";
    const int D = Wq.rows;
    if (Wq.cols != X.cols || Wo.rows != D || Wo.cols != D || K.cols != D || V.cols != D || V.rows != K.rows) {
        fail(op, "shape mismatch");
    }
    ensure_out(O, X.rows, D, X.dtype, X.device);
    if (X.rows == 0 || D == 0) return;
    const Tensor Q = project(X, Wq, bq);
    Tensor A = Tensor::empty_on(X.device, X.rows, D, X.dtype);
    gpu::flash_attention_forward(Q, K, V, d_mask, num_heads, causal, A);
    gpu::linear_forward_batched_ex(Wo, bo, A, 0, 0, nullptr, O);
}

void flash_attention_qkvo_forward(const Tensor& X, const Tensor* Ctx, const Tensor& Wq, const Tensor* bq,
                                  const Tensor& Wk, const Tensor* bk, const Tensor& Wv, const Tensor* bv,
                                  const Tensor& Wo, const Tensor* bo, const float* d_mask, int num_heads, bool causal,
                                  Tensor& O) {
    constexpr const char* op = "flash_attention_qkvo_forward";
    const Tensor& kv_in = (Ctx && Ctx->size() > 0) ? *Ctx : X;
    const int D = Wq.rows;
    if (Wq.cols != X.cols || Wk.rows != D || Wv.rows != D || Wk.cols != kv_in.cols || Wv.cols != kv_in.cols ||
        Wo.rows != D || Wo.cols != D) {
        fail(op, "shape mismatch");
    }
    ensure_out(O, X.rows, D, X.dtype, X.device);
    if (X.rows == 0 || D == 0) return;
    const Tensor Q = project(X, Wq, bq), Kp = project(kv_in, Wk, bk), Vp = project(kv_in, Wv, bv);
    Tensor A = Tensor::empty_on(X.device, X.rows, D, X.dtype);
    gpu::flash_attention_forward(Q, Kp, Vp, d_mask, num_heads, causal, A);
    gpu::linear_forward_batched_ex(Wo, bo, A, 0, 0, nullptr, O);
}

void fill_vtable_attention_flash(detail::OpsVTable& v) {
    fill(v.flash_attention_forward, &gpu::flash_attention_forward);
    fill(v.flash_attention_gqa_forward, &gpu::flash_attention_gqa_forward);
    fill(v.flash_attention_windowed_forward, &gpu::flash_attention_windowed_forward);
    fill(v.flash_attention_varlen_forward, &gpu::flash_attention_varlen_forward);
    fill(v.flash_attention_packed_qkv_forward, &gpu::flash_attention_packed_qkv_forward);
    fill(v.kv_cache_append, &gpu::kv_cache_append);
    fill(v.flash_attention_decode, &gpu::flash_attention_decode);
    fill(v.flash_attention_decode_masked, &gpu::flash_attention_decode_masked);
    fill(v.flash_attention_decode_len, &gpu::flash_attention_decode_len);
    fill(v.flash_attention_project_kv, &gpu::flash_attention_project_kv);
    fill(v.flash_attention_q_with_kv_cached_forward, &gpu::flash_attention_q_with_kv_cached_forward);
    fill(v.flash_attention_qkvo_forward, &gpu::flash_attention_qkvo_forward);
}

}  // namespace brotensor::gpu
