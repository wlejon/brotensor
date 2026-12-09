// CUDA registration of the GroupNorm, ResBlock and masked mean-pool ops (the
// LayerNorm / RMSNorm / softmax family is gpu/ops_norm.cpp, shared by every
// GPU backend).

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::detail::cuda {

using ::brotensor::Tensor;

void group_norm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta,
                        int N, int C, int H, int W, int num_groups, float eps, Tensor& Y);
void group_norm_backward(const Tensor& X, const Tensor& gamma, const Tensor& dY,
                         int N, int C, int H, int W, int num_groups, float eps,
                         Tensor& dX, Tensor& dGamma, Tensor& dBeta);
void resblock_forward(const Tensor& X,
                      const Tensor& gamma1, const Tensor& beta1,
                      const Tensor& W1, const Tensor* b1,
                      const Tensor* t_emb_shift,
                      const Tensor& gamma2, const Tensor& beta2,
                      const Tensor& W2, const Tensor* b2,
                      const Tensor* Wskip, const Tensor* bskip,
                      int N, int C_in, int C_out, int H, int Wd,
                      int num_groups, float eps,
                      Tensor& Y);
void resblock_forward_int8w_fp16(const Tensor& X,
                                 const Tensor& gamma1, const Tensor& beta1,
                                 const Tensor& W1_int8, const Tensor& s1,
                                 const Tensor* b1,
                                 const Tensor* t_emb_shift,
                                 const Tensor& gamma2, const Tensor& beta2,
                                 const Tensor& W2_int8, const Tensor& s2,
                                 const Tensor* b2,
                                 const Tensor* Wskip_int8, const Tensor* sskip,
                                 const Tensor* bskip,
                                 int N, int C_in, int C_out, int H, int Wd,
                                 int num_groups, float eps,
                                 Tensor& Y);
void resblock_backward(const Tensor& X,
                       const Tensor& gamma1, const Tensor& beta1,
                       const Tensor& W1, const Tensor* b1,
                       const Tensor* t_emb_shift,
                       const Tensor& gamma2, const Tensor& beta2,
                       const Tensor& W2, const Tensor* b2,
                       const Tensor* Wskip, const Tensor* bskip,
                       int N, int C_in, int C_out, int H, int Wd,
                       int num_groups, float eps,
                       const Tensor& dY,
                       Tensor& dX,
                       Tensor& dGamma1, Tensor& dBeta1,
                       Tensor& dW1, Tensor* db1,
                       Tensor* dt_emb_shift,
                       Tensor& dGamma2, Tensor& dBeta2,
                       Tensor& dW2, Tensor* db2,
                       Tensor* dWskip, Tensor* dbskip);
void masked_mean_pool_forward(const Tensor& X, const float* d_mask, Tensor& y);
void masked_mean_pool_backward(const Tensor& dY, const float* d_mask, int K, Tensor& dX);

void fill_cuda_vtable_norms(::brotensor::detail::OpsVTable& v) {
    v.group_norm_forward          = &group_norm_forward;
    v.group_norm_backward         = &group_norm_backward;
    v.resblock_forward            = &resblock_forward;
    v.resblock_backward           = &resblock_backward;
    v.resblock_forward_int8w_fp16 = &resblock_forward_int8w_fp16;
    v.masked_mean_pool_forward    = &masked_mean_pool_forward;
    v.masked_mean_pool_backward   = &masked_mean_pool_backward;
}

}  // namespace brotensor::detail::cuda
