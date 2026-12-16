// ─── CPU Gated Delta Rule ──────────────────────────────────────────────────
//
// FP32-only host implementation of the Gated DeltaNet matrix-valued recurrence
// used by hybrid linear-attention text decoders (the linear-attention layers
// alternate with standard gated attention, handled via flash_attention_decode).
//
// Per token t, per head h (FLA / HF Qwen3.5 ordering — decay applied BEFORE
// the delta read, so u_t is computed against the decayed state):
//   alpha_t  = exp(-softplus(a_raw_t) * exp(log_A_h))     (decay gate, in (0,1])
//   beta_t   = sigmoid(beta_raw_t)                         (write strength)
//   S_pre_t  = alpha_t * S_{t-1}                           (decayed state)
//   u_t      = S_pre_t k_t                                 (predicted v)
//   S_t      = S_pre_t + beta_t * (v_t - u_t) k_t^T
//   o_t      = S_t q_t
// per-head state S has shape (d_v, d_k); o_t in R^{d_v}, q_t/k_t in R^{d_k},
// v_t in R^{d_v}.
//
// The chunked WY/UT-transform exists for GPU throughput; on CPU a plain
// sequential scan is the same complexity and clearer. gated_delta_rule_chunked
// and gated_delta_rule_step therefore share the same inner loop; the only
// reason for two ops is the GPU split (where chunked prefill matters).

#include <brotensor/tensor.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace brotensor::detail::cpu {

namespace {

inline void check_fp32(const ::brotensor::Tensor& t,
                       const char* op, const char* name) {
    if (t.dtype != Dtype::FP32) {
        throw std::runtime_error(std::string(op) + ": " + name +
                                 " must be FP32 (CPU backend is FP32-only)");
    }
}

// log(1 + exp(x)) — numerically stable.
inline float softplus(float x) {
    return std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
}

// 1 / (1 + exp(-x)).
inline float sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = std::exp(x);
        return e / (1.0f + e);
    }
}

// Shared per-call validation and inner scan. Both chunked and step share these
// rules; only the op name differs in error messages.
void run_scan(const ::brotensor::Tensor& Q,
              const ::brotensor::Tensor& K,
              const ::brotensor::Tensor& V,
              const ::brotensor::Tensor& a_raw,
              const ::brotensor::Tensor& beta,
              const ::brotensor::Tensor& log_A,
              int num_heads, int d_k, int d_v,
              ::brotensor::Tensor& state,
              ::brotensor::Tensor& O,
              const char* op) {
    check_fp32(Q,     op, "Q");
    check_fp32(K,     op, "K");
    check_fp32(V,     op, "V");
    check_fp32(a_raw, op, "a_raw");
    check_fp32(beta,  op, "beta");
    check_fp32(log_A, op, "log_A");
    check_fp32(state, op, "state");

    if (num_heads <= 0 || d_k <= 0 || d_v <= 0) {
        throw std::runtime_error(std::string(op) +
                                 ": num_heads, d_k, d_v must be positive");
    }
    const std::int64_t qk_cols = static_cast<std::int64_t>(num_heads) * static_cast<std::int64_t>(d_k);
    const std::int64_t v_cols = static_cast<std::int64_t>(num_heads) * static_cast<std::int64_t>(d_v);
    const std::int64_t state_cols = static_cast<std::int64_t>(d_v) * static_cast<std::int64_t>(d_k);
    if (static_cast<std::int64_t>(Q.cols) != qk_cols || static_cast<std::int64_t>(K.cols) != qk_cols) {
        throw std::runtime_error(std::string(op) +
                                 ": Q/K cols must equal num_heads * d_k");
    }
    if (static_cast<std::int64_t>(V.cols) != v_cols) {
        throw std::runtime_error(std::string(op) +
                                 ": V.cols must equal num_heads * d_v");
    }
    if (K.rows != Q.rows || V.rows != Q.rows) {
        throw std::runtime_error(std::string(op) +
                                 ": Q/K/V row count mismatch");
    }
    if (a_raw.rows != Q.rows || a_raw.cols != num_heads) {
        throw std::runtime_error(std::string(op) +
                                 ": a_raw must be (L, num_heads)");
    }
    if (beta.rows != Q.rows || beta.cols != num_heads) {
        throw std::runtime_error(std::string(op) +
                                 ": beta must be (L, num_heads)");
    }
    if (log_A.rows != num_heads || log_A.cols != 1) {
        throw std::runtime_error(std::string(op) +
                                 ": log_A must be (num_heads, 1)");
    }
    if (state.rows != num_heads || static_cast<std::int64_t>(state.cols) != state_cols) {
        throw std::runtime_error(std::string(op) +
                                 ": state must be (num_heads, d_v*d_k)");
    }

    const int L  = Q.rows;
    const int Dq = Q.cols;
    const int Dv = V.cols;
    if (O.rows != L || O.cols != Dv || O.dtype != Dtype::FP32) {
        O.resize(L, Dv, Dtype::FP32);
    }
    if (L == 0) return;

    const float* Qp = Q.host_f32();
    const float* Kp = K.host_f32();
    const float* Vp = V.host_f32();
    const float* Ap = a_raw.host_f32();      // (L, num_heads)
    const float* Bp = beta.host_f32();       // (L, num_heads)
    const float* logA = log_A.host_f32();    // (num_heads, 1)
    float* Sp = state.host_f32_mut();        // (num_heads, d_v * d_k)
    float* Op = O.host_f32_mut();

    const std::size_t Sh_stride = static_cast<std::size_t>(d_v) * static_cast<std::size_t>(d_k);

    // Per head independently — each head has its own S, and there is no
    // cross-head interaction. We loop heads-outer / tokens-inner so the
    // d_v * d_k state stays hot in cache for the whole sequence.
    for (int h = 0; h < num_heads; ++h) {
        float* S = Sp + static_cast<std::size_t>(h) * Sh_stride;        // S[v, k] = S[v*d_k + k]
        const float exp_A = std::exp(logA[h]);

        for (int t = 0; t < L; ++t) {
            const float* qt = Qp + static_cast<std::size_t>(t) * static_cast<std::size_t>(Dq)
                                 + static_cast<std::size_t>(h) * static_cast<std::size_t>(d_k);
            const float* kt = Kp + static_cast<std::size_t>(t) * static_cast<std::size_t>(Dq)
                                 + static_cast<std::size_t>(h) * static_cast<std::size_t>(d_k);
            const float* vt = Vp + static_cast<std::size_t>(t) * static_cast<std::size_t>(Dv)
                                 + static_cast<std::size_t>(h) * static_cast<std::size_t>(d_v);

            const float a_raw_t = Ap[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_heads) + static_cast<std::size_t>(h)];
            const float beta_t  = sigmoid(Bp[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_heads) + static_cast<std::size_t>(h)]);
            // alpha = exp(-softplus(a_raw) * exp(log_A))  ∈ (0, 1]
            const float alpha = std::exp(-softplus(a_raw_t) * exp_A);

            // u = S * k  (shape d_v).  S row v stride d_k.
            // The output row (orow) doubles as scratch for delta_v between
            // the update pass and the output pass below — no separate
            // allocation needed.
            //
            // The recurrence per head per token is:
            //   1) u_v      = sum_k S[v,k] * k[k]          (against decayed S)
            //   2) delta_v  = v[v] - u_v
            //   3) S[v,k]   = alpha * S[v,k] + beta * delta_v * k[k]
            //   4) o_v      = sum_k S[v,k] * q[k]
            // computed in two passes per head per token:
            //   pass A: compute delta_v (needs u_v against decayed S), then
            //           update S in place.
            //   pass B: compute o_v from the updated S.

            // FLA / HF Qwen3.5 ordering: decay S FIRST, then compute u against
            // the decayed S, then add the delta-write. Without this ordering,
            // brotensor's recurrence diverges from HF's `torch_recurrent_gated
            // _delta_rule` at every token after the first by a factor that
            // depends on alpha, producing percent-level logit drift in
            // Qwen3.5-VL.
            //
            // u_v is computed against the decayed state S_decayed = alpha *
            // S_old, i.e. u_v = dot(S_decayed[v], k) = alpha * dot(S_old[v], k).
            // That lets us read S_old[v,:] once, derive u_v directly from it
            // (skipping the separately-materialized decayed-state pass), and
            // then overwrite the row in place with the final
            // S_new[v,k] = alpha * S_old[v,k] + beta * delta_v * k[k] —
            // safe in place since each element's write only consumes its own
            // pre-overwrite value. This folds what was a decay-only pass plus
            // a re-read-and-rewrite pass into a single pass (2 sweeps of the
            // state matrix total, counting the output pass below, instead of
            // 3).
            float* orow = Op + static_cast<std::size_t>(t) * static_cast<std::size_t>(Dv)
                             + static_cast<std::size_t>(h) * static_cast<std::size_t>(d_v);
            for (int v = 0; v < d_v; ++v) {
                float* Sv = S + static_cast<std::size_t>(v) * static_cast<std::size_t>(d_k);
                float u_v = 0.0f;
                for (int k = 0; k < d_k; ++k) u_v += Sv[k] * kt[k];
                u_v *= alpha;
                const float delta_v = vt[v] - u_v;
                orow[v] = delta_v;                  // stash delta in orow
                const float scale_v = beta_t * delta_v;
                for (int k = 0; k < d_k; ++k) {
                    Sv[k] = alpha * Sv[k] + scale_v * kt[k];
                }
            }
            // pass B — o = S @ q (overwrites the stashed delta)
            for (int v = 0; v < d_v; ++v) {
                const float* Sv = S + static_cast<std::size_t>(v) * static_cast<std::size_t>(d_k);
                float o_v = 0.0f;
                for (int k = 0; k < d_k; ++k) o_v += Sv[k] * qt[k];
                orow[v] = o_v;
            }
        }
    }
}

} // namespace

void gated_delta_rule_chunked(const ::brotensor::Tensor& Q,
                              const ::brotensor::Tensor& K,
                              const ::brotensor::Tensor& V,
                              const ::brotensor::Tensor& a_raw,
                              const ::brotensor::Tensor& beta,
                              const ::brotensor::Tensor& log_A,
                              int num_heads, int d_k, int d_v,
                              ::brotensor::Tensor& state,
                              ::brotensor::Tensor& O) {
    run_scan(Q, K, V, a_raw, beta, log_A,
             num_heads, d_k, d_v, state, O, "gated_delta_rule_chunked");
}

void gated_delta_rule_step(const ::brotensor::Tensor& Q,
                           const ::brotensor::Tensor& K,
                           const ::brotensor::Tensor& V,
                           const ::brotensor::Tensor& a_raw,
                           const ::brotensor::Tensor& beta,
                           const ::brotensor::Tensor& log_A,
                           int num_heads, int d_k, int d_v,
                           ::brotensor::Tensor& state,
                           ::brotensor::Tensor& O) {
    run_scan(Q, K, V, a_raw, beta, log_A,
             num_heads, d_k, d_v, state, O, "gated_delta_rule_step");
}

} // namespace brotensor::detail::cpu
