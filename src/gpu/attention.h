#pragma once

// One description of scaled dot-product attention for every GPU backend, and
// the dense (materialised) path over it. An AttnProblem is lq query rows over
// lk key rows with hq query heads and hkv KV heads (GQA), each row's keys
// chosen by a mode (op_codes.h):
//   FA_MODE_ROWS    q_offset + causal / window, keys [0, lk), optional mask
//   FA_MODE_VARLEN  cu_seqlens_q / cu_seqlens_k (device INT32), causal per sequence
//   FA_MODE_PACKED  per-row seq_bounds (device INT32, lq x 2), window
//   FA_MODE_LEN     device INT32 length n (aux), row qi causal over the first
//                   n - lq + 1 + qi keys
// Operands are device addresses (head 0, row 0); head h of Q is columns
// [h hd, (h+1) hd) of a row of stride ldq.

#include <brotensor/tensor.h>

#include <cmath>
#include <cstdint>

namespace brotensor::gpu {

struct AttnProblem {
    Device dev{};
    Dtype dt = Dtype::FP16;                              // Q, K, V and O
    std::uint64_t q = 0, k = 0, v = 0, o = 0;
    std::uint64_t mask = 0;                              // FP32 key mask (lk), 0 = none
    std::uint64_t aux = 0, aux2 = 0;                     // VARLEN / PACKED tables, LEN length
    int lq = 0, lk = 0;
    int ldq = 0, ldk = 0, ldo = 0;                       // row strides in elements (V shares ldk)
    int hd = 0, hq = 0, hkv = 0;
    int mode = 0;                                        // FA_MODE_*
    bool causal = false;
    int window = 0;
    int q_offset = 0;
    int nseq = 0;                                        // VARLEN
    float softcap = 0.0f;                                // > 0: tanh soft-capping
    bool maskpos = false;                                // masked decode with a window
    bool nan_safe = false;                               // masked V rows may hold NaN
    int max_lq = 0, max_lk = 0;                          // VARLEN: longest sequence (0 = unknown)
    const char* op = "attention";
};

// The flash-attention backward over device addresses (recompute-based: O is
// not read): `heads` heads of width hd at column h hd of each operand, dQ /
// dK / dV overwritten. Keys by mode as AttnProblem (ROWS, VARLEN, PACKED).
struct FlashBwd {
    Device dev{};
    Dtype dt = Dtype::FP16;                              // every operand
    std::uint64_t q = 0, k = 0, v = 0, g = 0;            // Q, K, V, dO
    std::uint64_t dq = 0, dk = 0, dv = 0;
    std::uint64_t mask = 0, aux = 0, aux2 = 0;
    int lq = 0, lk = 0;
    int ldq = 0, ldk = 0, ldg = 0;                       // V shares ldk
    int ldq_out = 0, ldk_out = 0;                        // dQ; dK and dV
    int hd = 0, heads = 0, mode = 0, window = 0, nseq = 0;
    bool causal = false;
    const char* op = "flash_attention_backward";
};

// Each backend owns its flash-attention kernels (tensor-core / cooperative-
// matrix tiles, row-wise FaRows with split-K, decode kernels, the dense path
// where it wins) and registers the forward and backward here; the attention
// ops in src/gpu build on them.
using FlashFn = void (*)(const AttnProblem& p);
using FlashBwdFn = void (*)(const FlashBwd& p);
void register_flash(DeviceType type, FlashFn fwd, FlashBwdFn bwd);

// Records the attention on p.dev. Throws if the device's backend registered none.
void flash(const AttnProblem& p);
void flash_backward(const FlashBwd& p);

// The backward kernels a backend's entry hands a FlashBwd to
// (flash_bwd_kernels.cpp). flash_backward_cm runs the cooperative-matrix
// kernel (FP16 / BF16, head width up to 128, 32-lane subgroups) and returns
// false for anything else; clustered = false turns off its clustered-layout
// fast path (a test hook). flash_backward_fma runs the FMA kernel for any
// dtype and head width up to 256.
bool flash_backward_cm(const FlashBwd& p, bool clustered = true);
void flash_backward_fma(const FlashBwd& p);

// The dense path: per pass of heads (and, for very long rows, of query rows)
//   S = Q_h K_h^T                  gpu::gemm, FP32 whatever the operands
//   P = softmax(scale S [+ bias])  MirKind::AttnSoftmax, P in the operands' dtype
//   O_h = P V_h                    gpu::gemm, into O's head columns
// Keys only by `mask` (no causal / window / modes); rows with a masked query
// or no valid key are zero. GQA runs one KV head at a time with K / V
// broadcast over its group. `probs`, when set, receives P as FP32
// (hq * lq, lk) and serves as the PV operand (FP32 runs only). Score memory
// is bounded: heads, then query rows, go in passes.
struct DenseExtras {
    float scale = NAN;               // NaN = 1 / sqrt(hd)
    std::uint64_t bias = 0;          // FP32 (hq * lq, lk), added after scaling
    long long bias_hs = -1;          // the bias's head stride in elements (-1 = lq * lk, 0 = shared)
    std::uint64_t qmask = 0;         // FP32 (lq): rows with qmask < 0.5 are zero
    bool mask_ge = false;            // key valid when mask >= 0.5 (else > 0.5)
    std::uint64_t probs = 0;
    // SAM's decomposed relative position (in place of bias and mask): FP32
    // Bh (hq * lq, 2 grid_h - 1) and Bw (hq * lq, 2 grid_w - 1), lq = grid_h grid_w;
    // key k of query q gains Bh[q, qh - kh + grid_h - 1] + Bw[q, qw - kw + grid_w - 1].
    std::uint64_t rel_h = 0, rel_w = 0;
    int grid_h = 0, grid_w = 0;
};

void dense_attention(const AttnProblem& p, const DenseExtras& x = {});

}  // namespace brotensor::gpu
