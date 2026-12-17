// ─── CPU inference-batched layernorm + causal-mask helper ──────────────────
//
// FP32 scalar host implementations.
//
//   layernorm_forward_inference_batched — per-row LayerNorm over an (R, D)
//       tensor: mean/variance per row, rstd = 1/sqrt(var + eps),
//       y = gamma * xhat + beta. FP32 only.
//
//   build_causal_mask_row — fills an (L, 1) mask: mask[k] = (k <= q) ? 1 : 0.
//       Its only
//       Tensor operand is the output; the dispatcher resolves the device
//       from `mask` itself (see src/ops.cpp::build_causal_mask_row).

#include <brotensor/tensor.h>
#include <brotensor/detail/cpu/thread_pool.h>
#include "cpu_jit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace brotensor::detail::cpu {

void layernorm_forward_inference_batched(const ::brotensor::Tensor& X_RD,
                                         const ::brotensor::Tensor& gamma,
                                         const ::brotensor::Tensor* beta,
                                         ::brotensor::Tensor& Y_RD,
                                         float eps) {
    const int R = X_RD.rows;
    const int D = X_RD.cols;
    if (Y_RD.rows != R || Y_RD.cols != D ||
        Y_RD.dtype != ::brotensor::Dtype::FP32) {
        Y_RD.resize(R, D, ::brotensor::Dtype::FP32);
    }
    if (R == 0 || D == 0) return;

    const float* xp = X_RD.host_f32();
    const float* gp = (gamma.size() > 0 && gamma.data != nullptr) ? gamma.host_f32() : nullptr;
    const float* bp = (beta && beta->size() > 0 && beta->data != nullptr) ? beta->host_f32() : nullptr;
    float* yp = Y_RD.host_f32_mut();

    if (gp && bp && jit::is_jit_available() && D >= 8) {
        jit::layernorm_forward_inference_batched(xp, gp, bp, eps, yp, R, D);
        return;
    }

    const float invD = 1.0f / static_cast<float>(D);
    // Each row owns Y's row exclusively (gamma/beta are read-only shared),
    // so this parallelizes across rows with no cross-thread writes.
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t rowi) {
        const int row = static_cast<int>(rowi);
        const float* xr = xp + static_cast<std::size_t>(row) * D;
        float* yr = yp + static_cast<std::size_t>(row) * D;

        // Two passes: mean, then the sum of squared deviations from it.
        // E[x^2] - E[x]^2 is one pass but cancels catastrophically once a row's
        // mean dominates its spread — a CLIP text row whose embedding sits near
        // 395 has both terms at ~1.6e5 in FP32, so their difference is noise and
        // lands negative about as often as not, making rstd NaN. Summing
        // deviations keeps every term non-negative, so var cannot go negative.
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += xr[i];
        const float mean = sum * invD;

        float sumsq = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float d = xr[i] - mean;
            sumsq += d * d;
        }
        const float var  = sumsq * invD;
        const float eps_safe = std::max(eps, 1e-12f);
        const float rstd = 1.0f / std::sqrt(std::max(var + eps_safe, 1e-12f));

        for (int i = 0; i < D; ++i) {
            const float xh = (xr[i] - mean) * rstd;
            const float g = gp ? gp[i] : 1.0f;
            yr[i] = bp ? (g * xh + bp[i]) : (g * xh);
        }
    });
}

void layernorm_forward_inference_batched_fp16(const ::brotensor::Tensor& X_RD,
                                              const ::brotensor::Tensor& gamma,
                                              const ::brotensor::Tensor* beta,
                                              ::brotensor::Tensor& Y_RD,
                                              float eps) {
    const int R = X_RD.rows;
    const int D = X_RD.cols;
    if (Y_RD.rows != R || Y_RD.cols != D ||
        Y_RD.dtype != ::brotensor::Dtype::FP16) {
        Y_RD.resize(R, D, ::brotensor::Dtype::FP16);
    }
    if (R == 0 || D == 0) return;

    const uint16_t* xp = X_RD.host_fp16();
    const uint16_t* gp = (gamma.size() > 0 && gamma.data != nullptr) ? gamma.host_fp16() : nullptr;
    const uint16_t* bp = (beta && beta->size() > 0 && beta->data != nullptr) ? beta->host_fp16() : nullptr;
    uint16_t* yp = Y_RD.host_fp16_mut();

    const float invD = 1.0f / static_cast<float>(D);
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t rowi) {
        const int row = static_cast<int>(rowi);
        const uint16_t* xr = xp + static_cast<std::size_t>(row) * D;
        uint16_t* yr = yp + static_cast<std::size_t>(row) * D;

        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += ::brotensor::fp16_bits_to_fp32(xr[i]);
        const float mean = sum * invD;

        float sumsq = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float d = ::brotensor::fp16_bits_to_fp32(xr[i]) - mean;
            sumsq += d * d;
        }
        const float var  = sumsq * invD;
        const float eps_safe = std::max(eps, 1e-12f);
        const float rstd = 1.0f / std::sqrt(std::max(var + eps_safe, 1e-12f));

        for (int i = 0; i < D; ++i) {
            const float xh = (::brotensor::fp16_bits_to_fp32(xr[i]) - mean) * rstd;
            const float g  = gp ? ::brotensor::fp16_bits_to_fp32(gp[i]) : 1.0f;
            const float b  = bp ? ::brotensor::fp16_bits_to_fp32(bp[i]) : 0.0f;
            yr[i] = ::brotensor::fp32_to_fp16_bits(g * xh + b);
        }
    });
}

void layernorm_forward_batched_with_caches(const ::brotensor::Tensor& X_RD,
                                           const ::brotensor::Tensor& gamma,
                                           const ::brotensor::Tensor& beta,
                                           ::brotensor::Tensor& Y_RD,
                                           ::brotensor::Tensor& Xhat_RD,
                                           ::brotensor::Tensor& Mean_R,
                                           ::brotensor::Tensor& Rstd_R,
                                           float eps) {
    const int R = X_RD.rows;
    const int D = X_RD.cols;
    if (Y_RD.rows != R || Y_RD.cols != D ||
        Y_RD.dtype != ::brotensor::Dtype::FP32) {
        Y_RD.resize(R, D, ::brotensor::Dtype::FP32);
    }
    if (Xhat_RD.rows != R || Xhat_RD.cols != D ||
        Xhat_RD.dtype != ::brotensor::Dtype::FP32) {
        Xhat_RD.resize(R, D, ::brotensor::Dtype::FP32);
    }
    if (Mean_R.rows != R || Mean_R.cols != 1 ||
        Mean_R.dtype != ::brotensor::Dtype::FP32) {
        Mean_R.resize(R, 1, ::brotensor::Dtype::FP32);
    }
    if (Rstd_R.rows != R || Rstd_R.cols != 1 ||
        Rstd_R.dtype != ::brotensor::Dtype::FP32) {
        Rstd_R.resize(R, 1, ::brotensor::Dtype::FP32);
    }
    if (R == 0 || D == 0) return;

    const float* xp = X_RD.host_f32();
    const float* gp = gamma.host_f32();
    const float* bp = beta.host_f32();
    float* yp = Y_RD.host_f32_mut();
    float* hp = Xhat_RD.host_f32_mut();
    float* mp = Mean_R.host_f32_mut();
    float* sp = Rstd_R.host_f32_mut();

    const float invD = 1.0f / static_cast<float>(D);
    // Each row owns its own slice of Y/Xhat/Mean/Rstd exclusively, so this
    // parallelizes across rows with no cross-thread writes.
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t rowi) {
        const int row = static_cast<int>(rowi);
        const float* xr = xp + static_cast<std::size_t>(row) * D;
        float* yr = yp + static_cast<std::size_t>(row) * D;
        float* hr = hp + static_cast<std::size_t>(row) * D;

        // Two-pass variance, for the cancellation reason spelled out in
        // layernorm_forward_inference_batched above.
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += xr[i];
        const float mean = sum * invD;

        float sumsq = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float d = xr[i] - mean;
            sumsq += d * d;
        }
        const float var  = sumsq * invD;
        const float eps_safe = std::max(eps, 1e-12f);
        const float rstd = 1.0f / std::sqrt(std::max(var + eps_safe, 1e-12f));

        mp[row] = mean;
        sp[row] = rstd;

        for (int i = 0; i < D; ++i) {
            const float xh = (xr[i] - mean) * rstd;
            hr[i] = xh;
            yr[i] = gp[i] * xh + bp[i];
        }
    });
}

void layernorm_backward_batched_with_caches(const ::brotensor::Tensor& dY_RD,
                                            const ::brotensor::Tensor& Xhat_RD,
                                            const ::brotensor::Tensor& gamma,
                                            const ::brotensor::Tensor& Rstd_R,
                                            ::brotensor::Tensor& dX_RD,
                                            ::brotensor::Tensor& dGamma,
                                            ::brotensor::Tensor& dBeta) {
    const int R = dY_RD.rows;
    const int D = dY_RD.cols;
    if (dX_RD.rows != R || dX_RD.cols != D ||
        dX_RD.dtype != ::brotensor::Dtype::FP32) {
        dX_RD.resize(R, D, ::brotensor::Dtype::FP32);
    }
    if (R == 0 || D == 0) return;

    const float* dyp = dY_RD.host_f32();
    const float* hp  = Xhat_RD.host_f32();
    const float* gp  = gamma.host_f32();
    const float* sp  = Rstd_R.host_f32();
    float* dxp = dX_RD.host_f32_mut();
    float* dgp = dGamma.host_f32_mut();
    float* dbp = dBeta.host_f32_mut();

    const float nf = static_cast<float>(D);

    // dGamma/dBeta accumulate dgp[i]/dbp[i] summed over every row — a shared
    // reduction across the row axis, not disjoint per row. So only the dX
    // pass (fully owned by its own row) is parallelized here; dGamma/dBeta
    // are accumulated afterwards in a separate, single-threaded pass (cheap:
    // dyr/hr are already materialized, no recomputation needed).
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t rowi) {
        const int row = static_cast<int>(rowi);
        const float* dyr = dyp + static_cast<std::size_t>(row) * D;
        const float* hr  = hp  + static_cast<std::size_t>(row) * D;
        float* dxr = dxp + static_cast<std::size_t>(row) * D;
        const float rstd = sp[row];

        float sum_dxh = 0.0f;
        float sum_dxh_xhat = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float dxh = dyr[i] * gp[i];
            sum_dxh += dxh;
            sum_dxh_xhat += dxh * hr[i];
        }
        const float scale = rstd / nf;
        for (int i = 0; i < D; ++i) {
            const float dxh = dyr[i] * gp[i];
            dxr[i] = scale * (nf * dxh - sum_dxh - hr[i] * sum_dxh_xhat);
        }
    });

    // Single-threaded: dGamma/dBeta reduce across rows, so they cannot be
    // split across threads without a race on dgp[i]/dbp[i].
    for (int row = 0; row < R; ++row) {
        const float* dyr = dyp + static_cast<std::size_t>(row) * D;
        const float* hr  = hp  + static_cast<std::size_t>(row) * D;
        for (int i = 0; i < D; ++i) {
            const float g = dyr[i];
            dgp[i] += g * hr[i];
            dbp[i] += g;
        }
    }
}

void build_causal_mask_row(int L, int q, ::brotensor::Tensor& mask) {
    if (mask.rows != L || mask.cols != 1 ||
        mask.dtype != ::brotensor::Dtype::FP32) {
        mask.resize(L, 1, ::brotensor::Dtype::FP32);
    }
    if (L <= 0) return;
    float* mp = mask.host_f32_mut();
    for (int k = 0; k < L; ++k) mp[k] = (k <= q) ? 1.0f : 0.0f;
}

} // namespace brotensor::detail::cpu
