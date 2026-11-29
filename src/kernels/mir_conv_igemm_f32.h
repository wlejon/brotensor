#pragma once

// FP32 implicit-GEMM 2D convolution MIR builder (groups == 1, arbitrary geometry).
// Params: X(0) Wt(1) bias(2) Y(3) part(4)
//         | Cin(5) H(6) W(7) Cout(8) kH(9) kW(10) sh(11) sw(12) ph(13) pw(14)
//           dh(15) dw(16) Ho(17) Wo(18) M(19) K(20) KHW(21) HWo(22) kz(23) n(24)
// Grid z splits K into kz-long ranges: split 0 writes Y (+ bias), split
// z > 0 writes part + (z-1) n, n = N Cout HWo; ConvAux op 7 folds part into Y.

#include <brass/mir/module.hpp>

namespace brotensor::kernels {

// A block is 256 threads over 128 output pixels x 64 channels, 8 x 4 a
// thread. idx32: X has < 2^31 elements (32-bit input offsets).
brass::Function* build_conv2d_igemm_f32_mir(brass::Module& mod, bool has_bias, bool vec_store, bool idx32);

}  // namespace brotensor::kernels
