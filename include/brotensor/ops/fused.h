#pragma once
// ─── brotensor ops/fused.h — fused residual and modulate norms ──────────────
//
// Each is one kernel on a GPU backend (any float dtype) and an AVX2 JIT kernel
// on the CPU for FP32; elsewhere the two separate ops run.

#include "../tensor.h"

namespace brotensor {

// In-place residual add (h += proj, rounded to h's dtype) then RMSNorm
// (out = rms_norm(h) * gamma), in one pass over h.
void fused_residual_rmsnorm(Tensor& h, const Tensor& proj, const Tensor& gamma,
                            float eps, Tensor& out);

// In-place residual add (x += res) then LayerNorm
// (out = layernorm(x) * gamma + beta), in one pass over x.
void fused_residual_layernorm(Tensor& x, const Tensor& res, const Tensor& gamma,
                              const Tensor& beta, float eps, Tensor& out);

// LayerNorm then AdaLN modulate: out = (layernorm(x) * gamma + beta) *
// (1 + scale) + shift, scale and shift per column.
void fused_layernorm_modulate(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                              const Tensor& scale, const Tensor& shift, float eps,
                              Tensor& out);

}  // namespace brotensor
