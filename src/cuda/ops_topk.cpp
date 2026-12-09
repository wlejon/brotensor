// CUDA registration of Laya's packed QKV attention; its RoPE and per-segment
// softmax features are shared with every GPU backend (src/gpu/ops_rope.cpp,
// src/gpu/ops_reduce.cpp).

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::detail::cuda {

using ::brotensor::Tensor;

void flash_attention_packed_qkv_forward(const Tensor& QKV, const Tensor& seq_bounds,
                                        int num_heads, int window, Tensor& O);
void flash_attention_packed_qkv_backward(const Tensor& QKV, const Tensor& dO, const Tensor& seq_bounds,
                                         int num_heads, int window, Tensor& dQKV);

void fill_cuda_vtable_packed_encoder(::brotensor::detail::OpsVTable& v) {
    v.flash_attention_packed_qkv_forward = &flash_attention_packed_qkv_forward;
    v.flash_attention_packed_qkv_backward = &flash_attention_packed_qkv_backward;
}

}  // namespace brotensor::detail::cuda
