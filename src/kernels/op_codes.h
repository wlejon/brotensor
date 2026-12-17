// Operation codes shared by the MIR kernel builders and the ops that launch
// them. A code is part of a kernel's MirKey, so every (kernel, code) pair is
// its own compiled kernel with the switch folded away. This file is part of
// the kernel source fingerprint: renumbering invalidates cached kernels.
#ifndef BROTENSOR_KERNELS_OP_CODES_H
#define BROTENSOR_KERNELS_OP_CODES_H

// Unary (mir_elementwise): y = f(x [, a, b])
#define UOP_COPY        0
#define UOP_RELU        1
#define UOP_TANH        2
#define UOP_SIGMOID     3
#define UOP_SILU        4
#define UOP_GELU_TANH   5
#define UOP_GELU_EXACT  6
#define UOP_QUICK_GELU  7
#define UOP_EXP         8
#define UOP_LOG         9
#define UOP_SIN         10
#define UOP_COS         11
#define UOP_RSQRT       12
#define UOP_ROUND       13
#define UOP_ELU         14   // a = alpha
#define UOP_LEAKY_RELU  15   // a = negative slope
#define UOP_ADD_SCALAR  16   // a = s
#define UOP_SCALE       17   // a = s
#define UOP_CLAMP       18   // a = lo, b = hi
#define UOP_SQRT        19
#define UOP_ABS         20
#define UOP_NEG         21
#define UOP_POW         22   // a = exponent

// Binary (mir_elementwise): y = f(y, x [, a, b])
#define BOP_ADD         0
#define BOP_MUL         1
#define BOP_DIV         2
#define BOP_AXPBY       3    // a * y + b * x
#define BOP_SUB         4
#define BOP_MAX         5
#define BOP_MIN         6

// ActBwd (mir_elementwise): dX = g(p, dY), p is x or y as the op's contract says
#define GOP_RELU        0    // p = x
#define GOP_TANH        1    // p = y
#define GOP_SIGMOID     2    // p = y
#define GOP_SILU        3    // p = x
#define GOP_GELU_TANH   4    // p = x
#define GOP_GELU_EXACT  5    // p = x
#define GOP_QUICK_GELU  6    // p = x
#define GOP_EXP         7    // p = x
#define GOP_LOG         8    // p = x, dX = dY / x
#define GOP_SIN         9    // p = x
#define GOP_COS         10   // p = x
#define GOP_RSQRT       11   // p = y
#define GOP_ELU         12   // p = x, a = alpha
#define GOP_LEAKY_RELU  13   // p = x, a = slope
#define GOP_PASS        14   // dX = dY (round's straight-through estimator)

// Bias (mir_elementwise)
#define BIAS_ROW        0    // y[i] += bias[i % D]
#define BIAS_CHANNEL    1    // y[i] += bias[(i / L) % C]

// GEMM epilogue activation (= brotensor::LinearActivation) and output mode
// (= brotensor::LinearEpilogue without the fast-accum flag).
#define LACT_NONE       0
#define LACT_RELU       1
#define LACT_GELU_TANH  2
#define LACT_GELU_EXACT 3
#define LACT_SILU       4
#define LACT_QUICK_GELU 5

#define EPI_STORE       0
#define EPI_ACCUM       1
#define EPI_GEGLU       2
#define EPI_SWIGLU      3
#define EPI_RESIDUAL_ADD 4

// Glu (mir_elementwise)
#define GLU_SWIGLU          0
#define GLU_GEGLU_TANH      1
#define GLU_GEGLU_EXACT     2
#define GLU_GEGLU_PAIRS     3
#define GLU_SWIGLU_BWD      4
#define GLU_GEGLU_TANH_BWD  5
#define GLU_GEGLU_EXACT_BWD 6

// Norm (mir_norm). Row modes run a workgroup per row; the column modes
// (NORM_COL_*, all >= NORM_COL_LN) a workgroup per 32 columns.
#define NORM_LN         0
#define NORM_RMS        1
#define NORM_L2         2
#define NORM_LN_BWD     3
#define NORM_RMS_BWD    4
#define NORM_L2_BWD     5
#define NORM_SOFTMAX    6
#define NORM_SM_BWD     7
#define NORM_RES_LN     8    // x += r (r in the xh slot), then LayerNorm of x
#define NORM_RES_RMS    9    // x += r (r in the xh slot), then RMSNorm of x
#define NORM_LN_MOD     10   // LayerNorm, then * (1 + s0[col]) + s1[col]
#define NORM_COL_LN     11
#define NORM_COL_RMS    12
#define NORM_COL_SUM    13   // g += column sums of x

// Rowvec (mir_elementwise): y = f(x, v[col] [, w[col]])
#define ROWVEC_MODULATE 0    // x * (1 + v) + w
#define ROWVEC_MUL      1    // x * v
#define ROWVEC_WHERE    2    // x != 0 ? v : w (elementwise)
#define ROWVEC_BCAST_ADD 3   // x + b (broadcast mode in flags: 0=(1,C), 1=(R,1), 2=(1,1), 3=(R,C))
#define ROWVEC_BCAST_SUB 4   // x - b
#define ROWVEC_BCAST_MUL 5   // x * b
#define ROWVEC_BCAST_DIV 6   // x / b

// Rope (mir_rope)
#define ROPE_THETA      0    // angles from theta_base, position = row + offset
#define ROPE_TABLE      1    // cos / sin tables (L, half)
#define ROPE_PERHEAD    2    // tables (L * heads, half)
#define ROPE_PACKED     3    // in place over Q and K of (L, 3 D), tables indexed by pos[row]
#define ROPE_MROPE      4    // three tables / position streams over sub-ranges of the pairs

// Flash attention (mir_fa_rows, mir_fa_cm): how a query row's key interval is found
#define FA_MODE_ROWS    0    // q_offset + causal / window over [0, lk)
#define FA_MODE_VARLEN  1    // cu_seqlens_q / cu_seqlens_k (+ causal within the sequence)
#define FA_MODE_PACKED  2    // per-row seq_bounds (+ |q - k| <= window / 2)
#define FA_MODE_LEN     3    // device length n = aux[0] clamped to [0, lk]: row qi causal over [0, n - lq + qi]

// AttnAux (mir_attn_small)
#define AUX_ROW_GATE    0    // y[r, c] = mask[r] >= 0.5 ? x[r, c] : 0 (FP32 x, y in DT)
#define AUX_HEAD_MEAN   1    // y[i] = mean_h x[h * n + i]

// Resample (mir_resample)
#define RS_INTERP           0    // nearest / bilinear / bicubic, half-pixel or corner-aligned
#define RS_DOWN_AVG2        1    // 2x2 average
#define RS_UP_NEAREST2_BWD  2    // dX = sum of the 2x2 dY block
#define RS_DOWN_AVG2_BWD    3    // dX = dY / 4
#define RS_ADAPTIVE_AVG     4    // adaptive average pool
#define RS_MAXPOOL          5    // max pool + INT32 flat-spatial argmax
#define RS_CONVEX           6    // RAFT convex upsample (softmax over 9 neighbours)
#define RS_DOWN_AVG3D       7    // 3D average pool (T,H,W) by (st,sh,sw)

// Remap (mir_remap): pure gathers, bit-exact for any element size
#define RM_PAD              0    // zero / reflect / replicate padding (and slice2d_backward)
#define RM_SLICE            1    // crop
#define RM_UP2              2    // nearest 2x upsample
#define RM_UNFOLD           3    // spatial-preserving im2col
#define RM_MERGE2           4    // 2x2 pixel-unshuffle into channels
#define RM_PSHUF            5    // DC-AE repeat_interleave + 2x pixel shuffle
#define RM_PATCH            6    // DiT unpatchify
#define RM_WIN_PART         7    // SAM window partition
#define RM_WIN_REV          8    // SAM window reverse
#define RM_GATHER_ROWS      9    // Y[m, :] = X[clamp(Idx[m]), :]
#define RM_SCATTER_ROWS     10   // X[Idx[m], :] = Y[m, :] (out-of-range rows skipped)
#define RM_PERMUTE          11   // arbitrary up to 5D axis permutation
#define RM_PAD3D            12   // 3D padding on (T, H, W) for causal video VAEs
#define RM_UP3D             13   // 3D nearest upsample on (T, H, W)

// Gnorm (mir_gnorm)
#define GN_STATS            0    // partial (count, mean, M2) per (sample, group, split)
#define GN_APPLY            1    // combine the partials, normalise, affine (+ SiLU)
#define GN_BN_INFER         2    // BatchNorm with running statistics
#define GN_L2_NCHW          3    // per-pixel L2 normalise over channels
#define GN_BIAS_GRAD        4    // dB[c] += sum over (n, hw) of dY (conv bias gradient)
#define GN_BWD_CH           5    // GroupNorm backward: per (sample, channel) sum dY, sum dY xhat; tile stats
#define GN_BWD_DX           6    // GroupNorm backward: dX
#define GN_BWD_PARAM        7    // GroupNorm backward: dGamma += , dBeta += (sums over the batch)

// ScatterAdd (mir_scatter)
#define SA_KEYS             0    // (row, m) sort keys, padded to a power of two
#define SA_LOCAL            1    // the whole bitonic sort in shared memory (P <= 512)
#define SA_STEP             2    // one global bitonic compare-exchange step
#define SA_SUM              3    // per destination row: sum its run of source rows

// ResampleBwd (mir_resample_bwd)
#define RB_INTERP           0    // nearest / bilinear half-pixel resample adjoint (gather)
#define RB_ADAPTIVE         1    // adaptive average pool adjoint (gather)
#define RB_PAD              2    // pad2d adjoint (gather)
#define RB_MAXPOOL          3    // max pool adjoint, one plane per invocation in output order

// Lstm (mir_lstm)
#define LS_FWD              0    // one step's activations, c and h
#define LS_BWD              1    // one step's pre-activation gradients and cell carry
#define LS_STEP             2    // inference: a step's W_hh h_{t-1}, gates, c and h, both directions

// Bnorm (mir_gnorm)
#define BN_TRAIN_FWD        0    // batch statistics, Y, saved mean / rstd, running-stat update
#define BN_TRAIN_BWD        1    // dX, dGamma += , dBeta +=

// Sampler (mir_diffusion)
#define SMP_DDIM            0
#define SMP_EULER           1
#define SMP_DPMPP_2M        2
#define SMP_TIMESTEP_EMB    3
#define SMP_IMAGE_NORM      4    // (x - mean[c]) / std[c]
#define SMP_U8_NHWC         5    // u8 NHWC -> NCHW, x * scale + bias

// Philox (mir_diffusion)
#define RNG_NORMAL          0
#define RNG_UNIFORM         1
#define RNG_BERNOULLI       2
#define RNG_TRUNCATED       3

// Quantised weight formats (mir_quant_helpers, GemvQ, GemmCm's QB, ConvCm's
// QA, Dequant); 0 means not quantised. INT8 and FP8 are the byte formats: one
// byte per weight, the row scale applied to the code.
#define QF_INT8             1    // int8, per-row/tensor/block FP32 scale
#define QF_Q8_0             2    // GGUF Q8_0
#define QF_Q4K              3    // GGUF Q4_K
#define QF_Q6K              4    // GGUF Q6_K
#define QF_FP8              5    // FP8 E4M3 (OCP e4m3fn), per-row/tensor/block FP32 scale
#define QF_FP8_E5M2         6    // FP8 E5M2 (IEEE high byte of FP16)
#define QF_Q4_0             7    // GGUF Q4_0 (32-elem, 18-byte blocks)
#define QF_Q5_0             8    // GGUF Q5_0 (32-elem, 22-byte blocks)
#define QF_Q5K              9    // GGUF Q5_K (256-elem, 176-byte superblocks)

// Hyper-connections + mixture of experts (mir_moe)
#define MOE_HNORM           0    // grouped RMS norm, one workgroup per (row, group)
#define MOE_HMIX            1    // mean over streams of sigmoid(u) * hn
#define MOE_HINJECT         2    // h[s] += 2 sigmoid(w[s]) o
#define MOE_PLE_GATE        3    // signed-sqrt dot gate per (row, stream)
#define MOE_ROUTE           4    // top-k router, one workgroup per row
#define MOE_COMBINE         5    // out (+)= sum over slots of wt * y
#define MOE_QSA_SELECT      6    // per-query top-k of complete token groups (mir_qsa)
#define MOE_ATTN_INDEXED    7    // attention over a query's listed cache rows (mir_qsa)
#define MOE_QUANT_Q4K       8    // rows to Q4_K blocks (mir_quantize)
#define MOE_QUANT_Q8_0      9    // rows to Q8_0 blocks (mir_quantize)
#define MOE_PLAN_COUNT      10   // each segment's pairs per expert (mir_moe_plan)
#define MOE_UNSORT          11   // grouped rows back to pair order, SwiGLU (mir_moe_plan)
#define MOE_PLAN_SCAN       12   // segment starts per expert, the row tiles (mir_moe_plan)
#define MOE_PLAN_PLACE      13   // pairs to their slots sorted by expert (mir_moe_plan)

// Audio (mir_audio)
#define AU_SNAKE            0
#define AU_SNAKE_BWD        1
#define AU_PAD              2
#define AU_PAD_BWD          3
#define AU_RESAMPLE         4
#define AU_RESAMPLE_BWD     5
#define AU_CAUSAL           6
#define AU_CONVT_BWD_W      7
#define AU_FSQ              8
#define AU_VQ               9
#define AU_COL2IM           10
#define AU_CONVT_FWD        11
#define AU_SINE_CYC         12   // sine_source_forward: per-frame cycle prefix
#define AU_SINE_SRC         13   // sine_source_forward: the samples
#define AU_CAUSAL_SEQ       14   // causal_conv1d_update (L > 1): Y parallel over (row, t)
#define AU_CAUSAL_STATE     15   // causal_conv1d_update (L > 1): roll state parallel over (row, s)

// Spectral (mir_spectral) and SP_BASIS's modes
#define SP_BASIS            0
#define SP_OLA              1
#define SP_STFT_ADJ         2
#define SP_ISTFT_ADJ        3
#define SP_CX_MUL           4
#define SP_CX_MUL_BWD       5
#define SP_CX_ABS           6
#define SP_CX_ABS_BWD       7
#define SP_CX_ANGLE         8
#define SP_CX_POLAR         9
#define SP_STFT_FFT         10   // stft: one block a frame, radix-2 FFT (aux0 = log2 n_fft)
#define SP_ISTFT_FFT        11   // istft: one block a frame, inverse FFT + window
#define BASIS_R2C           0
#define BASIS_C2R           1
#define BASIS_C2C           2

// Select (mir_select)
#define SEL_SAMPLE          0
#define SEL_COUNTER         1
#define SEL_MD              2
#define SEL_COMMIT          3

// Misc (mir_misc): small ops
#define MI_MEAN_POOL        0    // y[j] = mean over valid rows of x[:, j]
#define MI_MEAN_POOL_BWD    1    // dx[k, j] = valid(k) ? dy[j] / n_valid : 0
#define MI_SLOT_MASK        2    // mask[k] = x[off + k stride] > 0.5
#define MI_CAUSAL_ROW       3    // mask[k] = k <= q
#define MI_THRESHOLD_U8     4    // y[i] = x[i] > t (INT8 0 / 1)
#define MI_COUNT_ABOVE      5    // counts[r] = (#x > t_lo, #x > t_hi), one workgroup per row
#define MI_XAVIER           6    // splitmix64 uniform in [-limit, limit]
#define MI_SGD              7
#define MI_ADAM             8
#define MI_MSE_SAMPLE       9    // d = p - t, dp = d, loss = 0.5 d^2
#define MI_MSE_BWD          10   // dp = (2 / n) (p - t)
#define MI_MSE_SUM          11   // one workgroup: out[0] = sum (p - t)^2
#define MI_MOMENTS          12   // attention_token_moments, one workgroup per key
#define MI_BIAS_ACT         13   // StyleGAN3 bias_act
#define MI_BIAS_ACT_BWD     14
#define MI_BIAS_ACT_DB      15   // dB[c] += sum over (n, k) of the gradient, one workgroup per channel
#define MI_UPFIRDN          16   // upfirdn2d
#define MI_MODW             17   // modulated_conv2d's per-sample weights, one workgroup per (n, o)
#define MI_COL2IM2D         18   // conv_transpose2d's overlap-add
#define MI_DEFORM_COL       19   // deform_conv2d's bilinear im2col (no offsets: plain im2col)
#define MI_MODW_BWD         20   // modulated_conv2d_backward: dw'' -> dw' through the demodulation
#define MI_MODW_DS          21   // ds[n, i] = sum over (o, t) of dw'[n, o, i, t] W[o, i, t]
#define MI_MODW_DW          22   // dW[o, j] += sum over n of dw'[n, o, j] s[n, j / kk]

#endif
