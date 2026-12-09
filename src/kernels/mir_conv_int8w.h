#pragma once

// INT8-weight MIR kernels: the tensor-core implicit-GEMM convolution
// (2-stage mma.sync.m16n8k16 for 3x3 stride 1 / 2 and 1x1, CUDA) and the
// portable 16x16-tiled matmul_int8w_fp16.

#include <brass/mir/module.hpp>

#include <cstdint>

namespace brotensor::kernels {

// cfg_id: 0 = (3,3,1,1,1,1), 1 = (1,1,0,0,1,1), 2 = (3,3,1,1,2,2).
// Params: X(0) W_int8(1) scales(2) bias(3) Y(4)
//         | N(5) C_in(6) H(7) W(8) C_out(9) H_out(10) W_out(11) M_tot(12) HW_out(13) K_tot(14)
brass::Function* build_conv2d_int8w_mma_mir(brass::Module& mod, std::uint8_t cfg_id,
                                            bool has_bias, bool aligned_k8);

// 16x16 tiled W_int8(M, K) * scales(M) @ X(K, N) -> Y(M, N) FP16.
// Params: W(0) scales(1) X(2) Y(3) | M(4) N(5) K(6)
brass::Function* build_matmul_int8w_fp16_mir(brass::Module& mod);

}  // namespace brotensor::kernels
