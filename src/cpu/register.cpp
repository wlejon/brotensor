// ─── CPU backend registration (Part 1: Core, Activations, Spatial & Samplers) ───
//
// Builds the CPU OpsVTable (only the slots we implement; everything else
// stays nullptr — the dispatcher throws "not implemented on this backend"
// on null lookups), pairs it with the CPU AllocVTable from alloc.cpp, and
// hands them to the registry at static-init time. CPU is therefore always
// available without a prior brotensor::init() call.

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

#include <cstdint>
#include <vector>

namespace brotensor::detail::cpu {

// ── alloc.cpp ──
const AllocVTable& cpu_alloc_table();

// ── register_nn.cpp ──
void register_cpu_nn_ops(::brotensor::detail::OpsVTable& ops);

// ── Extended ops (ops_ext.cpp) ──
void sub_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void max_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void min_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void sqrt_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void abs_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void neg_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void pow_scalar_forward(const ::brotensor::Tensor& x, float exponent, ::brotensor::Tensor& y);
void broadcast_binary(const ::brotensor::Tensor& A, const ::brotensor::Tensor& B, int op, ::brotensor::Tensor& Y);
void where_forward(const ::brotensor::Tensor& Cond, const ::brotensor::Tensor& A, const ::brotensor::Tensor& B, ::brotensor::Tensor& Y);
void mean_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void mean_cols(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void max_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void min_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void permute_forward(const ::brotensor::Tensor& X, const int* dims, const int* perm, int ndim, ::brotensor::Tensor& Y);
void pad3d_forward(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                   int pt0, int pt1, int ph0, int ph1, int pw0, int pw1, int mode, ::brotensor::Tensor& Y);
void upsample_nearest_3d(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                         int st, int sh, int sw, ::brotensor::Tensor& Y);
void downsample_avg_3d(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                       int st, int sh, int sw, ::brotensor::Tensor& Y);
void dequant_gguf_to_fp16(const ::brotensor::Tensor& Wq, ::brotensor::Tensor& W_fp16);
void linear_forward_batched_gguf_fp16(const ::brotensor::Tensor& Wq, const ::brotensor::Tensor* bias,
                                      const ::brotensor::Tensor& X_BD, ::brotensor::Tensor& Y_BD);

// ── ops_impl.cpp — forward decls of the 16 implemented ops ──
void linear_forward(const ::brotensor::Tensor& W, const ::brotensor::Tensor& b,
                    const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void linear_backward(const ::brotensor::Tensor& W, const ::brotensor::Tensor& x,
                     const ::brotensor::Tensor& dY,
                     ::brotensor::Tensor& dX, ::brotensor::Tensor& dW,
                     ::brotensor::Tensor& dB);
void relu_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void relu_backward(const ::brotensor::Tensor& x, const ::brotensor::Tensor& dY,
                   ::brotensor::Tensor& dX);
void tanh_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void tanh_backward(const ::brotensor::Tensor& y, const ::brotensor::Tensor& dY,
                   ::brotensor::Tensor& dX);
void sigmoid_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void sigmoid_backward(const ::brotensor::Tensor& y, const ::brotensor::Tensor& dY,
                      ::brotensor::Tensor& dX);
void softmax_forward(const ::brotensor::Tensor& logits, ::brotensor::Tensor& probs,
                     const float* mask);
void softmax_rows_forward(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y,
                          int rows, int cols);
void softmax_backward(const ::brotensor::Tensor& probs,
                      const ::brotensor::Tensor& dProbs,
                      ::brotensor::Tensor& dLogits);
float softmax_xent_segment(const float* lp, const float* tp,
                           float* pp, float* dz,
                           int n, const float* mask);
float softmax_xent(const ::brotensor::Tensor& logits,
                   const ::brotensor::Tensor& target,
                   ::brotensor::Tensor& probs, ::brotensor::Tensor& dLogits,
                   const float* mask);
float mse_scalar(float pred, float target, float& dPred);
void add_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void add_scalar_inplace(::brotensor::Tensor& y, float s);
void add_channel_bias_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& bias, int C, int L);
void add_row_bias_inplace(::brotensor::Tensor& Y, const ::brotensor::Tensor& bias);
void xavier_init(::brotensor::Tensor& W, uint64_t& rng_state);

// ── ops_impl.cpp — forward decls of the 20 newly implemented ops ──
void sgd_step(::brotensor::Tensor& param, ::brotensor::Tensor& grad,
              ::brotensor::Tensor& velocity, float lr, float momentum);
void adam_step(::brotensor::Tensor& param, const ::brotensor::Tensor& grad,
               ::brotensor::Tensor& m, ::brotensor::Tensor& v,
               float lr, float beta1, float beta2, float eps, int step);
void scale_inplace(::brotensor::Tensor& y, float s);
void layernorm_forward(const ::brotensor::Tensor& x,
                       const ::brotensor::Tensor& gamma,
                       const ::brotensor::Tensor& beta,
                       ::brotensor::Tensor& y, ::brotensor::Tensor& xhat,
                       float& mean_out, float& rstd_out, float eps);
void layernorm_backward(const ::brotensor::Tensor& dY,
                        const ::brotensor::Tensor& xhat,
                        const ::brotensor::Tensor& gamma, float rstd,
                        ::brotensor::Tensor& dX,
                        ::brotensor::Tensor& dGamma, ::brotensor::Tensor& dBeta);
void attention_forward(const ::brotensor::Tensor& X,
                       const ::brotensor::Tensor& Wq, const ::brotensor::Tensor& Wk,
                       const ::brotensor::Tensor& Wv, const ::brotensor::Tensor& Wo,
                       const float* d_mask,
                       ::brotensor::Tensor& Q, ::brotensor::Tensor& K,
                       ::brotensor::Tensor& V, ::brotensor::Tensor& Attn,
                       ::brotensor::Tensor& Y_pre_Wo, ::brotensor::Tensor& O);
void attention_backward(const ::brotensor::Tensor& dO,
                        const ::brotensor::Tensor& X,
                        const ::brotensor::Tensor& Q, const ::brotensor::Tensor& K,
                        const ::brotensor::Tensor& V, const ::brotensor::Tensor& Attn,
                        const ::brotensor::Tensor& Y_pre_Wo,
                        const ::brotensor::Tensor& Wq, const ::brotensor::Tensor& Wk,
                        const ::brotensor::Tensor& Wv, const ::brotensor::Tensor& Wo,
                        const float* d_mask,
                        ::brotensor::Tensor& dX,
                        ::brotensor::Tensor& dWq, ::brotensor::Tensor& dWk,
                        ::brotensor::Tensor& dWv, ::brotensor::Tensor& dWo);
void mha_forward(const ::brotensor::Tensor& X,
                 const ::brotensor::Tensor& Wq, const ::brotensor::Tensor& Wk,
                 const ::brotensor::Tensor& Wv, const ::brotensor::Tensor& Wo,
                 const ::brotensor::Tensor* bq, const ::brotensor::Tensor* bk,
                 const ::brotensor::Tensor* bv, const ::brotensor::Tensor* bo,
                 const float* d_mask, int num_heads,
                 ::brotensor::Tensor& Qh, ::brotensor::Tensor& Kh,
                 ::brotensor::Tensor& Vh, ::brotensor::Tensor& Attnh,
                 ::brotensor::Tensor& Yconcat, ::brotensor::Tensor& O);
void mha_backward(const ::brotensor::Tensor& dO,
                  const ::brotensor::Tensor& X,
                  const ::brotensor::Tensor& Qh, const ::brotensor::Tensor& Kh,
                  const ::brotensor::Tensor& Vh, const ::brotensor::Tensor& Attnh,
                  const ::brotensor::Tensor& Yconcat,
                  const ::brotensor::Tensor& Wq, const ::brotensor::Tensor& Wk,
                  const ::brotensor::Tensor& Wv, const ::brotensor::Tensor& Wo,
                  const float* d_mask, int num_heads,
                  ::brotensor::Tensor& dX,
                  ::brotensor::Tensor& dWq, ::brotensor::Tensor& dWk,
                  ::brotensor::Tensor& dWv, ::brotensor::Tensor& dWo,
                  ::brotensor::Tensor* dbq, ::brotensor::Tensor* dbk,
                  ::brotensor::Tensor* dbv, ::brotensor::Tensor* dbo);
void concat_rows(const std::vector<const ::brotensor::Tensor*>& parts,
                 ::brotensor::Tensor& out);
void split_rows(const ::brotensor::Tensor& in,
                const std::vector<::brotensor::Tensor*>& parts);
void masked_mean_pool_forward(const ::brotensor::Tensor& X, const float* d_mask,
                              ::brotensor::Tensor& y);
void masked_mean_pool_backward(const ::brotensor::Tensor& dY, const float* d_mask,
                               int K, ::brotensor::Tensor& dX);
void build_slot_mask(const ::brotensor::Tensor& x, int offset, int K, int stride,
                     ::brotensor::Tensor& mask);
void copy_d2d(const ::brotensor::Tensor& src, int src_off,
              ::brotensor::Tensor& dst, int dst_off, int n);
void copy_d2d_strided(const ::brotensor::Tensor& src, int src_off, int src_pitch,
                      ::brotensor::Tensor& dst, int dst_off, int dst_pitch,
                      int width, int height);
void add_inplace_batched(::brotensor::Tensor& Y_BD,
                         const ::brotensor::Tensor& X_BD);
void linear_forward_batched(const ::brotensor::Tensor& W,
                            const ::brotensor::Tensor& bias,
                            const ::brotensor::Tensor& X_BD,
                            ::brotensor::Tensor& Y_BD);
void linear_backward_batched(const ::brotensor::Tensor& W,
                             const ::brotensor::Tensor& X_BD,
                             const ::brotensor::Tensor& dY_BD,
                             ::brotensor::Tensor& dX_BD,
                             ::brotensor::Tensor& dW,
                             ::brotensor::Tensor& dB);
void relu_forward_batched(const ::brotensor::Tensor& X_BD,
                          ::brotensor::Tensor& Y_BD);
void relu_backward_batched(const ::brotensor::Tensor& X_BD,
                           const ::brotensor::Tensor& dY_BD,
                           ::brotensor::Tensor& dX_BD);
void tanh_forward_batched(const ::brotensor::Tensor& X_BD,
                          ::brotensor::Tensor& Y_BD);
void tanh_backward_batched(const ::brotensor::Tensor& Y_BD,
                           const ::brotensor::Tensor& dY_BD,
                           ::brotensor::Tensor& dX_BD);
void mse_vec_per_sample(const ::brotensor::Tensor& pred,
                        const ::brotensor::Tensor& target,
                        ::brotensor::Tensor& dPred,
                        ::brotensor::Tensor& loss_per_sample);
void softmax_xent_fused_batched(const ::brotensor::Tensor& logits_BL,
                                const ::brotensor::Tensor& target_BL,
                                const float* d_mask_BL,
                                const int* d_head_offsets,
                                int n_heads,
                                ::brotensor::Tensor& probs_BL,
                                ::brotensor::Tensor& dLogits_BL,
                                ::brotensor::Tensor& loss_per_sample);
void bce_with_logits_fused_batched(const ::brotensor::Tensor& logits_BL,
                                   const ::brotensor::Tensor& target_BL,
                                   const float* d_mask_BL,
                                   float pos_weight,
                                   ::brotensor::Tensor& probs_BL,
                                   ::brotensor::Tensor& dLogits_BL,
                                   ::brotensor::Tensor& loss_per_sample);

// ── CHUNK 1 — elementwise.cpp / loss.cpp / embedding.cpp / concat.cpp /
//    public_reductions.cpp / layernorm_inference.cpp ──
void clamp(::brotensor::Tensor& y, float lo, float hi);
void mul_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void div_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x);
void axpby_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x,
                   float a, float b);
void threshold_u8(const ::brotensor::Tensor& X, float t,
                  ::brotensor::Tensor& Y);
void cast(const ::brotensor::Tensor& src, ::brotensor::Tensor& dst,
          ::brotensor::Dtype out_dtype);
float mse_vec_forward(const ::brotensor::Tensor& pred,
                      const ::brotensor::Tensor& target);
void mse_vec_backward(const ::brotensor::Tensor& pred,
                      const ::brotensor::Tensor& target,
                      ::brotensor::Tensor& dPred);
float softmax_xent_fused(const ::brotensor::Tensor& logits,
                         const ::brotensor::Tensor& target,
                         const float* d_mask,
                         ::brotensor::Tensor& probs,
                         ::brotensor::Tensor& dLogits);
void embedding_lookup_forward(const ::brotensor::Tensor& table,
                              const int32_t* d_idx, int B,
                              ::brotensor::Tensor& out);
void embedding_lookup_backward(const ::brotensor::Tensor& dOut,
                               const int32_t* d_idx, int B,
                               ::brotensor::Tensor& dTable);
void concat_batched_rows(const std::vector<const ::brotensor::Tensor*>& parts,
                         ::brotensor::Tensor& out);
void concat_nchw_channels(const std::vector<const ::brotensor::Tensor*>& parts,
                          int N, int H, int W,
                          const std::vector<int>& C_per_part,
                          ::brotensor::Tensor& out);
void concat_nchw_channels_backward(const ::brotensor::Tensor& dY,
                                   int N, int H, int W,
                                   const std::vector<int>& C_per_part,
                                   const std::vector<::brotensor::Tensor*>& parts);
void sum_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void sum_cols(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void argmax_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Idx);
void rows_count_above(const ::brotensor::Tensor& X, float t_lo, float t_hi,
                      ::brotensor::Tensor& counts);
void layernorm_forward_inference_batched(const ::brotensor::Tensor& X_RD,
                                         const ::brotensor::Tensor& gamma,
                                         const ::brotensor::Tensor* beta,
                                         ::brotensor::Tensor& Y_RD, float eps);
void layernorm_forward_inference_batched_fp16(const ::brotensor::Tensor& X_RD,
                                              const ::brotensor::Tensor& gamma,
                                              const ::brotensor::Tensor* beta,
                                              ::brotensor::Tensor& Y_RD, float eps);
void layernorm_forward_batched_with_caches(const ::brotensor::Tensor& X_RD,
                                           const ::brotensor::Tensor& gamma,
                                           const ::brotensor::Tensor& beta,
                                           ::brotensor::Tensor& Y_RD,
                                           ::brotensor::Tensor& Xhat_RD,
                                           ::brotensor::Tensor& Mean_R,
                                           ::brotensor::Tensor& Rstd_R,
                                           float eps);
void layernorm_backward_batched_with_caches(const ::brotensor::Tensor& dY_RD,
                                            const ::brotensor::Tensor& Xhat_RD,
                                            const ::brotensor::Tensor& gamma,
                                            const ::brotensor::Tensor& Rstd_R,
                                            ::brotensor::Tensor& dX_RD,
                                            ::brotensor::Tensor& dGamma,
                                            ::brotensor::Tensor& dBeta);
void build_causal_mask_row(int L, int q, ::brotensor::Tensor& mask);

// ── CHUNK 2 — activations.cpp / geglu.cpp / swiglu.cpp / matmul.cpp /
//    rope.cpp / rms_norm.cpp ──
void silu_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void silu_backward(const ::brotensor::Tensor& x, const ::brotensor::Tensor& dY,
                   ::brotensor::Tensor& dX);
void gelu_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void gelu_backward(const ::brotensor::Tensor& x, const ::brotensor::Tensor& dY,
                   ::brotensor::Tensor& dX);
void gelu_exact_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void gelu_exact_backward(const ::brotensor::Tensor& x,
                         const ::brotensor::Tensor& dY,
                         ::brotensor::Tensor& dX);
void quick_gelu_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y);
void quick_gelu_backward(const ::brotensor::Tensor& x,
                         const ::brotensor::Tensor& dY,
                         ::brotensor::Tensor& dX);
void geglu_forward(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void geglu_backward(const ::brotensor::Tensor& X, const ::brotensor::Tensor& dY,
                    ::brotensor::Tensor& dX);
void geglu_exact_forward(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void geglu_exact_backward(const ::brotensor::Tensor& X,
                          const ::brotensor::Tensor& dY,
                          ::brotensor::Tensor& dX);
void swiglu_forward(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y);
void swiglu_backward(const ::brotensor::Tensor& X, const ::brotensor::Tensor& dY,
                     ::brotensor::Tensor& dX);
void matmul(const ::brotensor::Tensor& A, const ::brotensor::Tensor& B,
            ::brotensor::Tensor& C);
void matmul_abt(const ::brotensor::Tensor& A, const ::brotensor::Tensor& B,
                ::brotensor::Tensor& C,
                int batch, int M, int N, int K,
                long long strideA, long long strideB, long long strideC,
                const ::brotensor::Tensor* bias, int act);
void matmul_backward(const ::brotensor::Tensor& A, const ::brotensor::Tensor& B,
                     const ::brotensor::Tensor& dC,
                     ::brotensor::Tensor& dA, ::brotensor::Tensor& dB);
void rope_forward(const ::brotensor::Tensor& X, int head_dim, int num_heads,
                  int seq_offset, float theta_base, ::brotensor::Tensor& Y);
void rope_backward(const ::brotensor::Tensor& dY, int head_dim, int num_heads,
                   int seq_offset, float theta_base, ::brotensor::Tensor& dX);
void rms_norm_forward(const ::brotensor::Tensor& X,
                      const ::brotensor::Tensor& gamma,
                      float eps, ::brotensor::Tensor& Y);
void rms_norm_backward(const ::brotensor::Tensor& X,
                       const ::brotensor::Tensor& gamma,
                       const ::brotensor::Tensor& dY, float eps,
                       ::brotensor::Tensor& dX, ::brotensor::Tensor& dGamma);

// ── CHUNK 3 — conv2d.cpp / group_norm.cpp ──
void conv2d_forward(const ::brotensor::Tensor& X, const ::brotensor::Tensor& Wt,
                    const ::brotensor::Tensor* bias,
                    int N, int C_in, int H, int W, int C_out, int kH, int kW,
                    int stride_h, int stride_w, int pad_h, int pad_w,
                    int dil_h, int dil_w, int groups, ::brotensor::Tensor& Y);
void conv2d_backward_input(const ::brotensor::Tensor& Wt,
                           const ::brotensor::Tensor& dY,
                           int N, int C_in, int H, int W,
                           int C_out, int kH, int kW,
                           int stride_h, int stride_w, int pad_h, int pad_w,
                           int dil_h, int dil_w, int groups,
                           ::brotensor::Tensor& dX);
void conv2d_backward_weight(const ::brotensor::Tensor& X,
                            const ::brotensor::Tensor& dY,
                            int N, int C_in, int H, int W,
                            int C_out, int kH, int kW,
                            int stride_h, int stride_w, int pad_h, int pad_w,
                            int dil_h, int dil_w, int groups,
                            ::brotensor::Tensor& dWt);
void conv2d_backward_bias(const ::brotensor::Tensor& dY,
                          int N, int C_out, int H_out, int W_out,
                          ::brotensor::Tensor& dB);
void deform_conv2d_forward(const ::brotensor::Tensor& X,
                           const ::brotensor::Tensor& offset,
                           const ::brotensor::Tensor* mask,
                           const ::brotensor::Tensor& Wt,
                           const ::brotensor::Tensor* bias,
                           int N, int C_in, int H, int W, int C_out, int kH, int kW,
                           int stride_h, int stride_w, int pad_h, int pad_w,
                           int dil_h, int dil_w, int groups, int deform_groups,
                           ::brotensor::Tensor& Y);
void conv3d_forward(const ::brotensor::Tensor& X, const ::brotensor::Tensor& Wt,
                    const ::brotensor::Tensor* bias,
                    int N, int C_in, int T, int H, int W,
                    int C_out, int kT, int kH, int kW,
                    int stride_t, int stride_h, int stride_w,
                    int pad_t, int pad_h, int pad_w,
                    int dil_t, int dil_h, int dil_w, int groups,
                    ::brotensor::Tensor& Y);
void group_norm_forward(const ::brotensor::Tensor& X,
                        const ::brotensor::Tensor& gamma,
                        const ::brotensor::Tensor& beta,
                        int N, int C, int H, int W, int num_groups,
                        float eps, ::brotensor::Tensor& Y);
void group_norm_backward(const ::brotensor::Tensor& X,
                         const ::brotensor::Tensor& gamma,
                         const ::brotensor::Tensor& dY,
                         int N, int C, int H, int W, int num_groups, float eps,
                         ::brotensor::Tensor& dX, ::brotensor::Tensor& dGamma,
                         ::brotensor::Tensor& dBeta);

// ── CHUNK 4 — resample.cpp / transpose.cpp / diffusion_samplers.cpp /
//    kv_cache.cpp ──
void upsample_nearest_2x(const ::brotensor::Tensor& X,
                         int N, int C, int H, int W, ::brotensor::Tensor& Y);
void upsample_bilinear_2x(const ::brotensor::Tensor& X,
                          int N, int C, int H, int W, ::brotensor::Tensor& Y);
void downsample_avg_2x(const ::brotensor::Tensor& X,
                       int N, int C, int H, int W, ::brotensor::Tensor& Y);
void upsample_nearest_2x_backward(const ::brotensor::Tensor& dY,
                                  int N, int C, int H, int W,
                                  ::brotensor::Tensor& dX);
void upsample_bilinear_2x_backward(const ::brotensor::Tensor& dY,
                                   int N, int C, int H, int W,
                                   ::brotensor::Tensor& dX);
void downsample_avg_2x_backward(const ::brotensor::Tensor& dY,
                                int N, int C, int H, int W,
                                ::brotensor::Tensor& dX);
void interp2d_forward(const ::brotensor::Tensor& X,
                      int N, int C, int H_in, int W_in,
                      int H_out, int W_out, int mode,
                      ::brotensor::Tensor& Y);
void interp2d_backward(const ::brotensor::Tensor& dY,
                       int N, int C, int H_in, int W_in,
                       int H_out, int W_out, int mode,
                       ::brotensor::Tensor& dX);
void interp2d_align_corners_forward(const ::brotensor::Tensor& X,
                                    int N, int C, int H_in, int W_in,
                                    int H_out, int W_out, int mode,
                                    ::brotensor::Tensor& Y);
void pad2d_forward(const ::brotensor::Tensor& X,
                   int N, int C, int H, int W,
                   int pad_top, int pad_bottom, int pad_left, int pad_right,
                   int mode, ::brotensor::Tensor& Y);
void pad2d_backward(const ::brotensor::Tensor& dY,
                    int N, int C, int H, int W,
                    int pad_top, int pad_bottom, int pad_left, int pad_right,
                    int mode, ::brotensor::Tensor& dX);
void unfold2d_forward(const ::brotensor::Tensor& X,
                      int N, int C, int H, int W, int kH, int kW,
                      int stride_h, int stride_w,
                      int pad_top, int pad_bottom, int pad_left, int pad_right,
                      int mode, ::brotensor::Tensor& Y);
void l2_normalize_nchw_forward(const ::brotensor::Tensor& X,
                               int N, int C, int H, int W, float eps,
                               ::brotensor::Tensor& Y);
void convex_upsample_forward(const ::brotensor::Tensor& X,
                             const ::brotensor::Tensor& Mask,
                             int N, int C, int H, int W, int scale,
                             ::brotensor::Tensor& Y);
void slice2d_forward(const ::brotensor::Tensor& X,
                     int N, int C, int H, int W,
                     int h0, int w0, int H_out, int W_out,
                     ::brotensor::Tensor& Y);
void slice2d_backward(const ::brotensor::Tensor& dY,
                      int N, int C, int H, int W,
                      int h0, int w0, int H_out, int W_out,
                      ::brotensor::Tensor& dX);
void top_k_rows(const ::brotensor::Tensor& X, int k,
                ::brotensor::Tensor& Vals, ::brotensor::Tensor& Idx);
void adaptive_avg_pool2d_forward(const ::brotensor::Tensor& X,
                                 int N, int C, int H, int W,
                                 int H_out, int W_out,
                                 ::brotensor::Tensor& Y);
void adaptive_avg_pool2d_backward(const ::brotensor::Tensor& dY,
                                  int N, int C, int H, int W,
                                  int H_out, int W_out,
                                  ::brotensor::Tensor& dX);
void max_pool2d_forward(const ::brotensor::Tensor& X,
                        int N, int C, int H, int W,
                        int kH, int kW, int stride_h, int stride_w,
                        int pad_h, int pad_w,
                        ::brotensor::Tensor& Y, ::brotensor::Tensor& Idx);
void max_pool2d_backward(const ::brotensor::Tensor& dY,
                         const ::brotensor::Tensor& Idx,
                         int N, int C, int H, int W, int H_out, int W_out,
                         ::brotensor::Tensor& dX);
void gather_rows(const ::brotensor::Tensor& X,
                 const ::brotensor::Tensor& Idx,
                 ::brotensor::Tensor& Y);
void scatter_rows_add(const ::brotensor::Tensor& dY,
                      const ::brotensor::Tensor& Idx, int R,
                      ::brotensor::Tensor& dX);
void scatter_rows(const ::brotensor::Tensor& Y,
                  const ::brotensor::Tensor& Idx,
                  ::brotensor::Tensor& X);
void conv_transpose2d_forward(const ::brotensor::Tensor& X,
                              const ::brotensor::Tensor& Wt,
                              const ::brotensor::Tensor* bias,
                              int N, int C_in, int H, int W,
                              int C_out, int kH, int kW,
                              int stride_h, int stride_w,
                              int pad_h, int pad_w,
                              int output_padding_h, int output_padding_w,
                              int dil_h, int dil_w, int groups,
                              ::brotensor::Tensor& Y);
void conv_transpose2d_backward_input(const ::brotensor::Tensor& Wt,
                                     const ::brotensor::Tensor& dY,
                                     int N, int C_in, int H, int W,
                                     int C_out, int kH, int kW,
                                     int stride_h, int stride_w,
                                     int pad_h, int pad_w,
                                     int output_padding_h, int output_padding_w,
                                     int dil_h, int dil_w, int groups,
                                     ::brotensor::Tensor& dX);
void conv_transpose2d_backward_weight(const ::brotensor::Tensor& X,
                                      const ::brotensor::Tensor& dY,
                                      int N, int C_in, int H, int W,
                                      int C_out, int kH, int kW,
                                      int stride_h, int stride_w,
                                      int pad_h, int pad_w,
                                      int output_padding_h, int output_padding_w,
                                      int dil_h, int dil_w, int groups,
                                      ::brotensor::Tensor& dWt);
void conv_transpose2d_backward_bias(const ::brotensor::Tensor& dY,
                                    int N, int C_out, int H_out, int W_out,
                                    ::brotensor::Tensor& dB);
void window_partition_forward(const ::brotensor::Tensor& X,
                              int N, int C, int H, int W, int window,
                              ::brotensor::Tensor& Y);
void window_reverse_forward(const ::brotensor::Tensor& X,
                            int N, int C, int H, int W, int window,
                            ::brotensor::Tensor& Y);
void nchw_to_sequence(const ::brotensor::Tensor& X,
                      int N, int C, int H, int W, ::brotensor::Tensor& Y);
void sequence_to_nchw(const ::brotensor::Tensor& X,
                      int N, int C, int H, int W, ::brotensor::Tensor& Y);
void ddim_step(const ::brotensor::Tensor& x_t,
               const ::brotensor::Tensor& eps_pred,
               float alpha_t, float alpha_prev, float sigma_t,
               ::brotensor::Tensor& x_prev);
void euler_step(const ::brotensor::Tensor& x_t,
                const ::brotensor::Tensor& eps_pred,
                float sigma_t, float sigma_prev,
                ::brotensor::Tensor& x_prev);
void dpmpp_2m_step(const ::brotensor::Tensor& x_t,
                   const ::brotensor::Tensor& eps_pred,
                   const ::brotensor::Tensor& x0_prev,
                   float sigma_t,
                   float c_xt, float c_x0t, float c_x0prev,
                   ::brotensor::Tensor& x_prev, ::brotensor::Tensor& x0_out);
void timestep_embedding(const ::brotensor::Tensor& timesteps,
                        int dim, float max_period, ::brotensor::Tensor& Y);
void kv_cache_append(const ::brotensor::Tensor& K_new,
                     const ::brotensor::Tensor& V_new, int cur_len,
                     ::brotensor::Tensor& K_cache, ::brotensor::Tensor& V_cache);
void flash_attention_decode(const ::brotensor::Tensor& Q,
                            const ::brotensor::Tensor& K_cache,
                            const ::brotensor::Tensor& V_cache,
                            int valid_len,
                            int num_q_heads, int num_kv_heads,
                            ::brotensor::Tensor& O,
                            float attn_softcap, int window);
void flash_attention_decode_masked(const ::brotensor::Tensor& Q,
                                   const ::brotensor::Tensor& K_cache,
                                   const ::brotensor::Tensor& V_cache,
                                   const float* d_mask,
                                   int num_q_heads, int num_kv_heads,
                                   ::brotensor::Tensor& O,
                                   float attn_softcap, int window);
void flash_attention_decode_len(const ::brotensor::Tensor& Q, const ::brotensor::Tensor& K_cache,
                                const ::brotensor::Tensor& V_cache, const int32_t* d_len, int num_q_heads,
                                int num_kv_heads, ::brotensor::Tensor& O);

} // namespace brotensor::detail::cpu

namespace {

struct CpuStaticRegistrar {
    CpuStaticRegistrar() {
        using namespace ::brotensor;
        using namespace ::brotensor::detail;

        OpsVTable ops{};   // zero-init — every slot nullptr by default

        ops.linear_forward       = &detail::cpu::linear_forward;
        ops.linear_backward      = &detail::cpu::linear_backward;
        ops.relu_forward         = &detail::cpu::relu_forward;
        ops.relu_backward        = &detail::cpu::relu_backward;
        ops.tanh_forward         = &detail::cpu::tanh_forward;
        ops.tanh_backward        = &detail::cpu::tanh_backward;
        ops.sigmoid_forward      = &detail::cpu::sigmoid_forward;
        ops.sigmoid_backward     = &detail::cpu::sigmoid_backward;
        ops.softmax_forward      = &detail::cpu::softmax_forward;
        ops.softmax_rows_forward = &detail::cpu::softmax_rows_forward;
        ops.softmax_backward     = &detail::cpu::softmax_backward;
        ops.softmax_xent         = &detail::cpu::softmax_xent;
        ops.softmax_xent_segment = &detail::cpu::softmax_xent_segment;
        ops.mse_scalar           = &detail::cpu::mse_scalar;
        ops.add_inplace          = &detail::cpu::add_inplace;
        ops.add_scalar_inplace   = &detail::cpu::add_scalar_inplace;
        ops.add_channel_bias_inplace = &detail::cpu::add_channel_bias_inplace;
        ops.add_row_bias_inplace     = &detail::cpu::add_row_bias_inplace;
        ops.xavier_init          = &detail::cpu::xavier_init;

        ops.sgd_step                 = &detail::cpu::sgd_step;
        ops.adam_step                = &detail::cpu::adam_step;
        ops.scale_inplace            = &detail::cpu::scale_inplace;
        ops.layernorm_forward        = &detail::cpu::layernorm_forward;
        ops.layernorm_backward       = &detail::cpu::layernorm_backward;
        ops.attention_forward        = &detail::cpu::attention_forward;
        ops.attention_backward       = &detail::cpu::attention_backward;
        ops.mha_forward              = &detail::cpu::mha_forward;
        ops.mha_backward             = &detail::cpu::mha_backward;
        ops.concat_rows              = &detail::cpu::concat_rows;
        ops.split_rows               = &detail::cpu::split_rows;
        ops.add_inplace_batched      = &detail::cpu::add_inplace_batched;
        ops.linear_forward_batched   = &detail::cpu::linear_forward_batched;
        ops.linear_backward_batched  = &detail::cpu::linear_backward_batched;
        ops.relu_forward_batched     = &detail::cpu::relu_forward_batched;
        ops.relu_backward_batched    = &detail::cpu::relu_backward_batched;
        ops.tanh_forward_batched     = &detail::cpu::tanh_forward_batched;
        ops.tanh_backward_batched    = &detail::cpu::tanh_backward_batched;
        ops.mse_vec_per_sample       = &detail::cpu::mse_vec_per_sample;
        ops.softmax_xent_fused_batched = &detail::cpu::softmax_xent_fused_batched;
        ops.bce_with_logits_fused_batched = &detail::cpu::bce_with_logits_fused_batched;
        ops.masked_mean_pool_forward  = &detail::cpu::masked_mean_pool_forward;
        ops.masked_mean_pool_backward = &detail::cpu::masked_mean_pool_backward;
        ops.build_slot_mask           = &detail::cpu::build_slot_mask;
        ops.copy_d2d                  = &detail::cpu::copy_d2d;
        ops.copy_d2d_strided          = &detail::cpu::copy_d2d_strided;

        // ── CHUNK 1 ──
        ops.clamp                      = &detail::cpu::clamp;
        ops.mul_inplace                = &detail::cpu::mul_inplace;
        ops.div_inplace                = &detail::cpu::div_inplace;
        ops.axpby_inplace              = &detail::cpu::axpby_inplace;
        ops.threshold_u8               = &detail::cpu::threshold_u8;
        ops.cast                       = &detail::cpu::cast;
        ops.mse_vec_forward            = &detail::cpu::mse_vec_forward;
        ops.mse_vec_backward           = &detail::cpu::mse_vec_backward;
        ops.softmax_xent_fused         = &detail::cpu::softmax_xent_fused;
        ops.embedding_lookup_forward   = &detail::cpu::embedding_lookup_forward;
        ops.embedding_lookup_backward  = &detail::cpu::embedding_lookup_backward;
        ops.concat_batched_rows        = &detail::cpu::concat_batched_rows;
        ops.concat_nchw_channels       = &detail::cpu::concat_nchw_channels;
        ops.concat_nchw_channels_backward
                                       = &detail::cpu::concat_nchw_channels_backward;
        ops.sum_rows                   = &detail::cpu::sum_rows;
        ops.sum_cols                   = &detail::cpu::sum_cols;
        ops.argmax_rows                = &detail::cpu::argmax_rows;
        ops.rows_count_above           = &detail::cpu::rows_count_above;
        ops.layernorm_forward_inference_batched
                                       = &detail::cpu::layernorm_forward_inference_batched;
        ops.layernorm_forward_inference_batched_fp16
                                       = &detail::cpu::layernorm_forward_inference_batched_fp16;
        ops.layernorm_forward_batched_with_caches
                                       = &detail::cpu::layernorm_forward_batched_with_caches;
        ops.layernorm_backward_batched_with_caches
                                       = &detail::cpu::layernorm_backward_batched_with_caches;
        ops.build_causal_mask_row      = &detail::cpu::build_causal_mask_row;

        // ── CHUNK 2 ──
        ops.silu_forward               = &detail::cpu::silu_forward;
        ops.silu_backward              = &detail::cpu::silu_backward;
        ops.gelu_forward               = &detail::cpu::gelu_forward;
        ops.gelu_backward              = &detail::cpu::gelu_backward;
        ops.gelu_exact_forward         = &detail::cpu::gelu_exact_forward;
        ops.gelu_exact_backward        = &detail::cpu::gelu_exact_backward;
        ops.quick_gelu_forward         = &detail::cpu::quick_gelu_forward;
        ops.quick_gelu_backward        = &detail::cpu::quick_gelu_backward;
        ops.geglu_forward              = &detail::cpu::geglu_forward;
        ops.geglu_backward             = &detail::cpu::geglu_backward;
        ops.geglu_exact_forward        = &detail::cpu::geglu_exact_forward;
        ops.geglu_exact_backward       = &detail::cpu::geglu_exact_backward;
        ops.swiglu_forward             = &detail::cpu::swiglu_forward;
        ops.swiglu_backward            = &detail::cpu::swiglu_backward;
        ops.matmul                     = &detail::cpu::matmul;
        ops.matmul_abt                 = &detail::cpu::matmul_abt;
        ops.matmul_backward            = &detail::cpu::matmul_backward;
        ops.rope_forward               = &detail::cpu::rope_forward;
        ops.rope_backward              = &detail::cpu::rope_backward;
        ops.rms_norm_forward           = &detail::cpu::rms_norm_forward;
        ops.rms_norm_backward          = &detail::cpu::rms_norm_backward;

        // ── CHUNK 3 ──
        ops.conv2d_forward             = &detail::cpu::conv2d_forward;
        ops.conv2d_backward_input      = &detail::cpu::conv2d_backward_input;
        ops.conv2d_backward_weight     = &detail::cpu::conv2d_backward_weight;
        ops.conv2d_backward_bias       = &detail::cpu::conv2d_backward_bias;
        ops.deform_conv2d_forward      = &detail::cpu::deform_conv2d_forward;
        ops.conv3d_forward             = &detail::cpu::conv3d_forward;
        // conv3d_int8w_fp16_forward is GPU-only; CPU slot left null.
        ops.group_norm_forward         = &detail::cpu::group_norm_forward;
        ops.group_norm_backward        = &detail::cpu::group_norm_backward;

        // ── CHUNK 4 ──
        ops.upsample_nearest_2x          = &detail::cpu::upsample_nearest_2x;
        ops.upsample_bilinear_2x         = &detail::cpu::upsample_bilinear_2x;
        ops.downsample_avg_2x            = &detail::cpu::downsample_avg_2x;
        ops.upsample_nearest_2x_backward = &detail::cpu::upsample_nearest_2x_backward;
        ops.upsample_bilinear_2x_backward
                                         = &detail::cpu::upsample_bilinear_2x_backward;
        ops.downsample_avg_2x_backward   = &detail::cpu::downsample_avg_2x_backward;
        ops.interp2d_forward             = &detail::cpu::interp2d_forward;
        ops.interp2d_backward            = &detail::cpu::interp2d_backward;
        ops.interp2d_align_corners_forward = &detail::cpu::interp2d_align_corners_forward;
        ops.pad2d_forward                = &detail::cpu::pad2d_forward;
        ops.pad2d_backward               = &detail::cpu::pad2d_backward;
        ops.slice2d_forward              = &detail::cpu::slice2d_forward;
        ops.slice2d_backward             = &detail::cpu::slice2d_backward;
        ops.unfold2d_forward             = &detail::cpu::unfold2d_forward;
        ops.l2_normalize_nchw_forward    = &detail::cpu::l2_normalize_nchw_forward;
        ops.convex_upsample_forward      = &detail::cpu::convex_upsample_forward;
        ops.top_k_rows                   = &detail::cpu::top_k_rows;
        ops.adaptive_avg_pool2d_forward  = &detail::cpu::adaptive_avg_pool2d_forward;
        ops.adaptive_avg_pool2d_backward = &detail::cpu::adaptive_avg_pool2d_backward;
        ops.max_pool2d_forward           = &detail::cpu::max_pool2d_forward;
        ops.max_pool2d_backward          = &detail::cpu::max_pool2d_backward;
        ops.gather_rows                  = &detail::cpu::gather_rows;
        ops.scatter_rows_add             = &detail::cpu::scatter_rows_add;
        ops.scatter_rows                 = &detail::cpu::scatter_rows;
        ops.conv_transpose2d_forward     = &detail::cpu::conv_transpose2d_forward;
        ops.conv_transpose2d_backward_input
                                         = &detail::cpu::conv_transpose2d_backward_input;
        ops.conv_transpose2d_backward_weight
                                         = &detail::cpu::conv_transpose2d_backward_weight;
        ops.conv_transpose2d_backward_bias
                                         = &detail::cpu::conv_transpose2d_backward_bias;
        ops.window_partition_forward     = &detail::cpu::window_partition_forward;
        ops.window_reverse_forward       = &detail::cpu::window_reverse_forward;
        ops.nchw_to_sequence             = &detail::cpu::nchw_to_sequence;
        ops.sequence_to_nchw             = &detail::cpu::sequence_to_nchw;
        ops.ddim_step                    = &detail::cpu::ddim_step;
        ops.euler_step                   = &detail::cpu::euler_step;
        ops.dpmpp_2m_step                = &detail::cpu::dpmpp_2m_step;
        ops.timestep_embedding           = &detail::cpu::timestep_embedding;
        ops.kv_cache_append              = &detail::cpu::kv_cache_append;
        ops.flash_attention_decode       = &detail::cpu::flash_attention_decode;
        ops.flash_attention_decode_masked
                                         = &detail::cpu::flash_attention_decode_masked;
        ops.flash_attention_decode_len   = &detail::cpu::flash_attention_decode_len;

        // ── CHUNKs 5+ (attention, audio, spectral, vision, StyleGAN3, quant) ──
        detail::cpu::register_cpu_nn_ops(ops);

        // ── Extended ops (ops_ext.cpp) ──
        ops.sub_inplace                      = &detail::cpu::sub_inplace;
        ops.max_inplace                      = &detail::cpu::max_inplace;
        ops.min_inplace                      = &detail::cpu::min_inplace;
        ops.sqrt_forward                     = &detail::cpu::sqrt_forward;
        ops.abs_forward                      = &detail::cpu::abs_forward;
        ops.neg_forward                      = &detail::cpu::neg_forward;
        ops.pow_scalar_forward               = &detail::cpu::pow_scalar_forward;
        ops.broadcast_binary                 = &detail::cpu::broadcast_binary;
        ops.where_forward                    = &detail::cpu::where_forward;
        ops.mean_rows                        = &detail::cpu::mean_rows;
        ops.mean_cols                        = &detail::cpu::mean_cols;
        ops.max_rows                         = &detail::cpu::max_rows;
        ops.min_rows                         = &detail::cpu::min_rows;
        ops.permute_forward                  = &detail::cpu::permute_forward;
        ops.pad3d_forward                    = &detail::cpu::pad3d_forward;
        ops.upsample_nearest_3d              = &detail::cpu::upsample_nearest_3d;
        ops.downsample_avg_3d                = &detail::cpu::downsample_avg_3d;
        ops.dequant_gguf_to_fp16             = &detail::cpu::dequant_gguf_to_fp16;
        ops.linear_forward_batched_gguf_fp16 = &detail::cpu::linear_forward_batched_gguf_fp16;

        detail::register_backend(Device::CPU, ops,
                                 detail::cpu::cpu_alloc_table());
    }
};

static CpuStaticRegistrar g_cpu_registrar{};

} // anonymous namespace
