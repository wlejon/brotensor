// CUDA registration of the packed-encoder ops (Laya's packed QKV attention and
// RoPE); segment_softmax_stats, their per-segment softmax features, is shared
// with every GPU backend in src/gpu/ops_reduce.cpp.

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::detail::cuda {

using ::brotensor::Tensor;

// Defined in flash_attention_packed.cu / flash_attention_packed_backward.cu / ops_rope.cpp.
void flash_attention_packed_qkv_forward(const Tensor& QKV, const Tensor& seq_bounds,
                                        int num_heads, int window, Tensor& O);
void flash_attention_packed_qkv_backward(const Tensor& QKV, const Tensor& dO, const Tensor& seq_bounds,
                                         int num_heads, int window, Tensor& dQKV);
void rope_qkv_packed_inplace(Tensor& QKV, const Tensor& cos_tbl, const Tensor& sin_tbl,
                             const Tensor& pos, int num_heads, int head_dim);

void fill_cuda_vtable_packed_encoder(::brotensor::detail::OpsVTable& v) {
    v.flash_attention_packed_qkv_forward = &flash_attention_packed_qkv_forward;
    v.flash_attention_packed_qkv_backward = &flash_attention_packed_qkv_backward;
    v.rope_qkv_packed_inplace = &rope_qkv_packed_inplace;
}

}  // namespace brotensor::detail::cuda
