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

#include <cstdint>

namespace brotensor::kernels {

struct Conv2dMmaCfg {
    std::uint32_t bm, bn, warps_m, warps_n, threads, min_ctas_per_sm;
};

inline constexpr Conv2dMmaCfg kConv2dMmaCfgs[2] = {
    {64u, 64u, 2u, 2u, 128u, 3u},   // cfg 0: 4 warps
    {128u, 64u, 4u, 2u, 256u, 2u},  // cfg 1: 8 warps (larger M)
};

// cfg 0: 64 pixels x 64 channels, 4 warps; cfg 1: 128 x 64, 8 warps.
// aligned_k4: K % 4 == 0 and Wt (and X in GEMM mode) 16-byte aligned.
// gemm: X is a row-major (M, K) matrix, Y = X Wt^T (+ bias) row-major
// (M, Cout): the 1x1 conv over N = M images with H = W = 1, its A tile
// loaded along K rather than along pixels.
// split: operands split x = hi + lo into two BF16 values and summed as
// hi hi + hi lo + lo hi, three MMAs: FP32's range and ~17 bits of operand
// precision, against FP16's 11 bits and 65504 limit in one MMA.
brass::Function* build_conv2d_igemm_mma_mir(brass::Module& mod, bool has_bias, bool aligned_k4, int cfg,
                                            bool gemm, bool split);

}  // namespace brotensor::kernels
