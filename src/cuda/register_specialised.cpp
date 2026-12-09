// `fill_cuda_vtable_specialised`: the CUDA registration of the KV-cache/decode,
// INT8 weight-only, GGUF quantised-weight and diffusion-sampler ops, defined
// across the CUDA op files.

#include <brotensor/tensor.h>
#include <brotensor/detail/dispatch.h>

#include <cstdint>

namespace brotensor::detail::cuda {

using ::brotensor::Tensor;

void ddim_step(const Tensor& x_t, const Tensor& eps_pred, float alpha_t, float alpha_prev, float sigma_t,
               Tensor& x_prev);
void euler_step(const Tensor& x_t, const Tensor& eps_pred, float sigma_t, float sigma_prev, Tensor& x_prev);
void dpmpp_2m_step(const Tensor& x_t, const Tensor& eps_pred, const Tensor& x0_prev, float sigma_t, float c_xt,
                   float c_x0t, float c_x0prev, Tensor& x_prev, Tensor& x0_out);
void timestep_embedding(const Tensor& timesteps, int dim, float max_period, Tensor& Y);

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
    // Diffusion samplers
    v.ddim_step          = &ddim_step;
    v.euler_step         = &euler_step;
    v.dpmpp_2m_step      = &dpmpp_2m_step;
    v.timestep_embedding = &timestep_embedding;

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
