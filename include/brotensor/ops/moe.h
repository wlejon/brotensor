#pragma once

// brotensor ops/moe.h — mixture-of-experts layers and hyper-connected
// residual streams (Qwen4): the grouped stream norm, the stream mix and
// injection, the PLE stream gate, the top-k router, the expert-indexed
// quantized linear and the weighted combine. Forward-only. FP32 accumulation.
// The GPU backends take FP32 / FP16 / BF16 storage where noted; the CPU runs
// FP32 throughout.

#include "../tensor.h"

namespace brotensor {

// ─── Hyper-connections ─────────────────────────────────────────────────────
// A hyper-connected residual holds S streams of width D side by side: a row
// is (S * D) wide, stream s at columns [s * D, (s + 1) * D).

// Y = each D-wide group of X RMS-normed on its own, times gamma.
//   X: (R, G * D) FP32 / FP16 / BF16.  gamma: G * D FP32 elements (the whole
//   gain: a checkpoint's 1 + w is folded in by the caller).
//   Y: (R, G * D) of dtype `out` (FP32 / FP16 / BF16), resized.
void hyper_norm(const Tensor& X, const Tensor& gamma, int D, float eps, Dtype out, Tensor& Y);

// Y[r, d] = (1 / S) * sum over s of sigmoid(U[r, s*D + d]) * Hn[r, s*D + d].
//   U, Hn: (R, S * D) of one dtype.  Y: (R, D) of Hn's dtype, resized.
void hyper_mix(const Tensor& U, const Tensor& Hn, int S, Tensor& Y);

// H[r, s*D + d] += 2 * sigmoid(W[r, s]) * O[r, d], in place.
//   H: (R, S * D).  O: (R, D).  W: (R, >= S), read with row pitch W.cols
//   (the first S columns), any float dtype.
void hyper_inject(Tensor& H, const Tensor& O, const Tensor& W, int S);

// The PLE stream gate. Per row r and stream s:
//   g = <K[r, s, :], Q[r, s, :]> / sqrt(D);  g = sign(g) * sqrt(max(|g|, 1e-6))
//   Y[r, s*D + d] = sigmoid(g) * V[r, d]
//   K, Q: (R, S * D) of one dtype.  V: (R, D).  Y: (R, S * D) of V's dtype.
void ple_gate(const Tensor& K, const Tensor& Q, const Tensor& V, int S, Tensor& Y);

// ─── Mixture of experts ────────────────────────────────────────────────────

// Top-k routing over each row's E expert logits (the first E columns):
// Idx[r, j] the j-th largest (ties to the smaller index), Wt[r, j] its
// softmax probability, renormalized over the k chosen when `normalize`.
// When logits has E + 1 columns, column E is a shared expert's gate logit:
// slot k is expert E with weight sigmoid(logits[r, E]).
//   logits: (R, E) or (R, E + 1) FP32.  Idx: (R, k [+1]) INT32.  Wt: (R, k [+1]) FP32.
void moe_route(const Tensor& logits, int E, int k, bool normalize, Tensor& Idx, Tensor& Wt);

// The expert linear: for each of the R * S (row, slot) pairs p,
//   Y[p, :] = W_e @ x_p   with e = Idx[p] and W_e rows [e * N, (e + 1) * N) of W,
// x_p = X[p / S] when X has R rows (one input per row) or X[p] when it has
// R * S. `swiglu`: W_e's rows are [gate; up] halves and
// Y[p, i] = silu(gate_i . x) * (up_i . x), N / 2 wide.
//   W: (experts * N, K) Q8_0 / Q4_K / Q6_K.  Idx: (R, S) INT32 device-resident
//   (graph-capturable).  X: FP16 / BF16 on a GPU (FP32 on the CPU).
//   Y: (R * S, N or N / 2) of X's dtype, resized.
void moe_linear(const Tensor& W, int experts, const Tensor& Idx, const Tensor& X, bool swiglu, Tensor& Y);

// Out[r, :] (+)= sum over s of Wt[r, s] * Y[r * S + s, :].
//   Y: (R * S, D).  Wt: (R, S) FP32.  Out: (R, D) of Y's dtype, resized when
//   not `accumulate`.
void moe_combine(const Tensor& Y, const Tensor& Wt, Tensor& Out, bool accumulate = false);

// ─── Query-selected sparse attention ───────────────────────────────────────
// A query attends to the token groups an indexer scores highest, plus the
// tokens of its own unfinished group.

// Row r is the query at position pos = Pos[0] + r. Of the groups of `ratio`
// tokens complete by then (cg = (pos + 1) / ratio, at most Scores.cols), all
// when cg <= k, else the k scoring highest (ties to the smaller index), in
// ascending order, each as its `ratio` positions; then the positions
// cg * ratio .. pos of the unfinished group. Unused slots hold -1.
//   Scores: (R, G) FP32.  Pos: INT32, element 0 read on the device (graph-capturable).
//   Idx: (R, k * ratio + ratio - 1) INT32, resized.
void qsa_select(const Tensor& Scores, const Tensor& Pos, int ratio, int k, Tensor& Idx);

// Attention of each query over the cache rows its Idx row lists (-1 skipped),
// query head h reading key / value head h / (nq / nkv), scale 1 / sqrt(hd):
//   Q: (R, nq * hd).  K, V: (rows, nkv * hd) of Q's dtype — FP16 / BF16 on a
//   GPU, FP32 on the CPU.  Idx: (R, n) INT32, at least one row listed per
//   query.  O: (R, nq * hd) of Q's dtype, resized. On a GPU the nq / nkv
//   heads sharing a kv head span at most 2048 values, and hd is 12 to 3072.
void attention_indexed(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& Idx, int nq, int nkv,
                       Tensor& O);

}  // namespace brotensor
