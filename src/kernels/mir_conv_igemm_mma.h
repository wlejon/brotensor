#pragma once

// FP32 implicit-GEMM 2D convolution on the tensor cores (groups == 1,
// arbitrary geometry): X and Wt are FP32 in memory, rounded to FP16 as they
// are staged into shared memory, multiplied with mma.m16n8k16 into FP32
// accumulators; Y is FP32. Same parameters as build_conv2d_igemm_f32_mir:
//   X(0) Wt(1) bias(2) Y(3) part(4)
//   | Cin(5) H(6) W(7) Cout(8) kH(9) kW(10) sh(11) sw(12) ph(13) pw(14)
//     dh(15) dw(16) Ho(17) Wo(18) M(19) K(20) KHW(21) HWo(22) kz(23) n(24)
// kz is a multiple of 32. Grid: x = M tiles, y = Cout tiles of 64, z = K
// splits; split 0 writes Y (+ bias), split z > 0 writes part + (z-1) n,
// which ConvAux op 7 adds into Y. X must have < 2^31 elements.

#include <brass/mir/module.hpp>

namespace brotensor::kernels {

// cfg 0: 64 pixels x 64 channels, 4 warps; cfg 1: 128 x 64, 8 warps.
// aligned_k4: K % 4 == 0 and Wt 16-byte aligned (vector weight loads).
brass::Function* build_conv2d_igemm_mma_mir(brass::Module& mod, bool has_bias, bool aligned_k4, int cfg);

}  // namespace brotensor::kernels
