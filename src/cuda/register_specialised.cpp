// `fill_cuda_vtable_specialised`: the CUDA registration of the batched linear,
// MSE loss, embedding lookup, KV-cache/decode, INT8 weight-only and GGUF
// quantised-weight ops, defined across the CUDA op files.

#include <brotensor/tensor.h>
#include <brotensor/detail/dispatch.h>

#include <cstdint>

namespace brotensor::detail::cuda {

using ::brotensor::Tensor;

void linear_forward_batched(const Tensor& W, const Tensor& bias,
                            const Tensor& X_BD, Tensor& Y_BD);
void linear_backward_batched(const Tensor& W, const Tensor& X_BD,
                             const Tensor& dY_BD,
                             Tensor& dX_BD, Tensor& dW, Tensor& dB);

float mse_vec_forward(const Tensor& pred, const Tensor& target);
void mse_vec_backward(const Tensor& pred, const Tensor& target, Tensor& dPred);
void mse_vec_per_sample(const Tensor& pred, const Tensor& target,
                        Tensor& dPred, Tensor& loss_per_sample);
void embedding_lookup_forward(const Tensor& table, const int32_t* d_idx,
                              int B, Tensor& out);

void kv_cache_append(const Tensor& K_new, const Tensor& V_new,
                     int cur_len, Tensor& K_cache, Tensor& V_cache);
void flash_attention_decode(const Tensor& Q,
                            const Tensor& K_cache, const Tensor& V_cache,
                            int valid_len, int num_q_heads, int num_kv_heads,
                            Tensor& O, float attn_softcap, int window);
void flash_attention_decode_masked(const Tensor& Q,
                                   const Tensor& K_cache, const Tensor& V_cache,
                                   const float* d_mask,
                                   int num_q_heads, int num_kv_heads,
                                   Tensor& O, float attn_softcap, int window);
void flash_attention_decode_len(const Tensor& Q, const Tensor& K_cache, const Tensor& V_cache,
                                const int32_t* d_len, int num_q_heads, int num_kv_heads, Tensor& O);

void matmul_int8w_fp16(const Tensor& W_int8, const Tensor& scales,
                       const Tensor& X, Tensor& Y);
void linear_forward_batched_int8w_fp16(const Tensor& W_int8, const Tensor& scales,
                                       const Tensor* bias,
                                       const Tensor& X_BD, Tensor& Y_BD);
void conv2d_int8w_fp16_forward(const Tensor& X, const Tensor& W_int8,
                               const Tensor& scales, const Tensor* bias,
                               int N, int C_in, int H, int W,
                               int C_out, int kH, int kW,
                               int stride_h, int stride_w,
                               int pad_h, int pad_w,
                               int dil_h, int dil_w, int groups,
                               Tensor& Y);

void dequant_q4k_to_fp16(const Tensor& W_q4k, Tensor& W_fp16);
void linear_forward_q4k_fp16(const Tensor& W_q4k, const Tensor* bias,
                             const Tensor& x, Tensor& y);
void linear_forward_batched_q4k_fp16(const Tensor& W_q4k, const Tensor* bias,
                                     const Tensor& X_BD, Tensor& Y_BD);

void dequant_q8_0_to_fp16(const Tensor& W_q8, Tensor& W_fp16);
void linear_forward_q8_0_fp16(const Tensor& W_q8, const Tensor* bias,
                              const Tensor& x, Tensor& y);
void linear_forward_batched_q8_0_fp16(const Tensor& W_q8, const Tensor* bias,
                                      const Tensor& X_BD, Tensor& Y_BD);

void dequant_q6k_to_fp16(const Tensor& W_q6k, Tensor& W_fp16);
void linear_forward_q6k_fp16(const Tensor& W_q6k, const Tensor* bias,
                             const Tensor& x, Tensor& y);
void linear_forward_batched_q6k_fp16(const Tensor& W_q6k, const Tensor* bias,
                                     const Tensor& X_BD, Tensor& Y_BD);

void fill_cuda_vtable_specialised(::brotensor::detail::OpsVTable& v) {
    // Batched (inference) + batched backward
    v.linear_forward_batched   = &linear_forward_batched;
    v.linear_backward_batched  = &linear_backward_batched;

    // Losses
    v.mse_vec_forward          = &mse_vec_forward;
    v.mse_vec_backward         = &mse_vec_backward;
    v.mse_vec_per_sample       = &mse_vec_per_sample;

    // Embedding
    v.embedding_lookup_forward  = &embedding_lookup_forward;

    // KV-cache + decode
    v.kv_cache_append                = &kv_cache_append;
    v.flash_attention_decode         = &flash_attention_decode;
    v.flash_attention_decode_masked  = &flash_attention_decode_masked;
    v.flash_attention_decode_len     = &flash_attention_decode_len;

    // INT8 weight-only paths
    v.matmul_int8w_fp16                 = &matmul_int8w_fp16;
    v.linear_forward_batched_int8w_fp16 = &linear_forward_batched_int8w_fp16;
    v.conv2d_int8w_fp16_forward         = &conv2d_int8w_fp16_forward;

    // GGUF Q4_K (W4A16) paths
    v.dequant_q4k_to_fp16              = &dequant_q4k_to_fp16;
    v.linear_forward_q4k_fp16          = &linear_forward_q4k_fp16;
    v.linear_forward_batched_q4k_fp16  = &linear_forward_batched_q4k_fp16;

    // GGUF Q8_0 (W8A16-style) paths
    v.dequant_q8_0_to_fp16              = &dequant_q8_0_to_fp16;
    v.linear_forward_q8_0_fp16          = &linear_forward_q8_0_fp16;
    v.linear_forward_batched_q8_0_fp16  = &linear_forward_batched_q8_0_fp16;

    // GGUF Q6_K (W6A16) paths
    v.dequant_q6k_to_fp16              = &dequant_q6k_to_fp16;
    v.linear_forward_q6k_fp16          = &linear_forward_q6k_fp16;
    v.linear_forward_batched_q6k_fp16  = &linear_forward_batched_q6k_fp16;
}

} // namespace brotensor::detail::cuda
