#pragma once

// The ops written once for every GPU backend over gpu::launch (launch.h).
// A backend registers its launcher and then calls fill_vtable, which installs
// these ops in the slots its own fill functions left null (a backend-specific
// tuned path, registered first, keeps its slot). No kernel or brass headers
// here: Objective-C++ backend files include it.

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::gpu {

void fill_vtable(detail::OpsVTable& v);

// Sets an op-table slot unless the backend already has.
template <typename Fn>
inline void fill(Fn& slot, Fn fn) {
    if (!slot) slot = fn;
}

// The families fill_vtable installs.
void fill_vtable_norm(detail::OpsVTable& v);

void fill_vtable_elementwise(detail::OpsVTable& v);
void fill_vtable_reduce(detail::OpsVTable& v);
void fill_vtable_delta(detail::OpsVTable& v);
void fill_vtable_moe(detail::OpsVTable& v);
void fill_vtable_loss(detail::OpsVTable& v);
void fill_vtable_copy(detail::OpsVTable& v);
void fill_vtable_rope(detail::OpsVTable& v);
void fill_vtable_misc(detail::OpsVTable& v);
void fill_vtable_sampling(detail::OpsVTable& v);
void fill_vtable_gnorm(detail::OpsVTable& v);
void fill_vtable_spatial(detail::OpsVTable& v);
void fill_vtable_lstm(detail::OpsVTable& v);
void fill_vtable_linear(detail::OpsVTable& v);
void fill_vtable_attention_dense(detail::OpsVTable& v);
void fill_vtable_attention_bwd(detail::OpsVTable& v);
void fill_vtable_attention_flash(detail::OpsVTable& v);
void fill_vtable_attention_flash_bwd(detail::OpsVTable& v);
void fill_vtable_diffusion(detail::OpsVTable& v);
void fill_vtable_conv(detail::OpsVTable& v);
void fill_vtable_vision(detail::OpsVTable& v);
void fill_vtable_quant(detail::OpsVTable& v);
void fill_vtable_audio(detail::OpsVTable& v);
void fill_vtable_spectral(detail::OpsVTable& v);
void fill_vtable_filtered_lrelu(detail::OpsVTable& v);
void fill_vtable_resblock(detail::OpsVTable& v);

// pad1d of rows single-channel rows of length L (the STFT's centring); no
// argument checks beyond the kernel's.
void audio_pad1d(const Tensor& X, int rows, int L, int pad_left, int pad_right, int mode, Tensor& Y);

// Shared ops the backends' own op files call directly.
void add_inplace(Tensor& y, const Tensor& x);
void add_channel_bias_inplace(Tensor& y, const Tensor& bias, int C, int L);
void cast(const Tensor& src, Tensor& dst, Dtype out_dtype);
void silu_forward(const Tensor& x, Tensor& y);
void silu_backward(const Tensor& x, const Tensor& dY, Tensor& dX);
void copy_d2d(const Tensor& src, int src_off, Tensor& dst, int dst_off, int n);
void copy_d2d_strided(const Tensor& src, int src_off, int src_pitch, Tensor& dst, int dst_off, int dst_pitch,
                      int width, int height);

// out (X.cols elements of X's dtype) += the column sums of X, FP32
// accumulation: the bias gradients of the linear ops.
void column_sum_accumulate(const Tensor& X, Tensor& out);

// The matrix ops other backend op files compose (ops_linear.cpp).
void matmul(const Tensor& A, const Tensor& B, Tensor& C);
void linear_forward_batched(const Tensor& W, const Tensor& bias, const Tensor& X, Tensor& Y);
void linear_forward_batched_fp16(const Tensor& W, const Tensor* bias, const Tensor& X, Tensor& Y);
void linear_forward_batched_fp16_act(const Tensor& W, const Tensor* bias, const Tensor& X, int act, Tensor& Y);
void linear_forward_batched_ex(const Tensor& W, const Tensor* bias, const Tensor& X, int act, int epilogue,
                               Tensor* workspace, Tensor& Y);
void linear_backward_batched(const Tensor& W, const Tensor& X, const Tensor& dY, Tensor& dX, Tensor& dW,
                             Tensor& dB);

// The flash-attention cores the composites call (ops_attention_flash*.cpp).
void flash_attention_forward(const Tensor& Q, const Tensor& K, const Tensor& V, const float* d_mask, int num_heads,
                             bool causal, Tensor& O);
void flash_attention_backward(const Tensor& Q, const Tensor& K, const Tensor& V, const Tensor& O, const Tensor& dO,
                              const float* d_mask, int num_heads, bool causal, Tensor& dQ, Tensor& dK, Tensor& dV);

// GroupNorm (+ SiLU) over NCHW: y = norm(x) * gamma + beta, x and y in one
// dtype (y may alias x). The resblocks call it on raw pointers.
void group_norm(const char* op, Device dev, const void* x, const void* gamma, const void* beta, void* y, Dtype dt,
                int n, int c, int hw, int groups, float eps, bool silu);
void group_norm_silu_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta, int N, int C, int H, int W,
                             int num_groups, float eps, Tensor& Y);
void group_norm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta, int N, int C, int H, int W,
                        int num_groups, float eps, Tensor& Y);
void gather_rows(const Tensor& X, const Tensor& Idx, Tensor& Y);
void slice2d_forward(const Tensor& X, int N, int C, int H, int W, int h0, int w0, int H_out, int W_out, Tensor& Y);
void pad2d_forward(const Tensor& X, int N, int C, int H, int W, int pad_top, int pad_bottom, int pad_left,
                   int pad_right, int mode, Tensor& Y);
void group_norm_backward(const Tensor& X, const Tensor& gamma, const Tensor& dY, int N, int C, int H, int W,
                         int num_groups, float eps, Tensor& dX, Tensor& dGamma, Tensor& dBeta);

// The convolutions the resblocks, audio ops and INT8 fallbacks compose
// (ops_conv.cpp, ops_vision.cpp).
void conv2d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W, int C_out,
                    int kH, int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                    Tensor& Y);
void conv2d_backward_input(const Tensor& Wt, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                           int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                           Tensor& dX);
void conv2d_backward_weight(const Tensor& X, const Tensor& dY, int N, int C_in, int H, int W, int C_out, int kH,
                            int kW, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups,
                            Tensor& dWt);
void conv2d_backward_bias(const Tensor& dY, int N, int C_out, int H_out, int W_out, Tensor& dB);
void conv3d_forward(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int T, int H, int W,
                    int C_out, int kT, int kH, int kW, int stride_t, int stride_h, int stride_w, int pad_t,
                    int pad_h, int pad_w, int dil_t, int dil_h, int dil_w, int groups, Tensor& Y);
bool conv_transpose2d_gemm(const Tensor& X, const Tensor& Wt, const Tensor* bias, int N, int C_in, int H, int W,
                           int C_out, int kH, int kW, int sh, int sw, int ph, int pw, int dh, int dw, int groups,
                           int Ho, int Wo, Tensor& Y);
void conv2d_int8w_fp16_forward(const Tensor& X, const Tensor& W, const Tensor& scales, const Tensor* bias, int N,
                               int C_in, int H, int Wd, int C_out, int kH, int kW, int stride_h, int stride_w,
                               int pad_h, int pad_w, int dil_h, int dil_w, int groups, Tensor& Y);

}  // namespace brotensor::gpu
