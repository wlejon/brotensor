#pragma once

// Quantization / scaling helper MIR builders:
//   rowscale  (per-row power-of-two A exponents for CoopMat BF16/FP32)
//   wq_rows   (quantize_rows / dequantize_rows INT8 & FP8 E4M3)
//   dequant   (QF_INT8 / QF_FP8 / QF_Q8_0 / QF_Q4K / QF_Q6K -> FP16)

#include "../jit/gpu_mir_emit_detail.h"

#include <cstdint>

namespace brotensor::kernels {

// Params: (ptr a, ptr out, i32 m, i32 k, i32 lda, i32 sa)
brass::Function* build_gemm_rowscale_mir(brass::Module& mod, Dtype dt, bool ta, bool vec);

// mode: 0 = quantize_rows, 1 = dequantize_rows; fp8: true = FP8 E4M3, false = INT8.
// Params: (ptr w, ptr q, ptr scale, i32 rows, i32 k)
brass::Function* build_wq_rows_mir(brass::Module& mod, std::uint32_t mode, Dtype dt, bool fp8);

// fmt: QF_INT8, QF_FP8, QF_FP8_E5M2, QF_Q8_0, QF_Q4K, QF_Q6K, QF_Q4_0, QF_Q5_0, QF_Q5K.
// out_dt: FP16 / BF16 / FP32; flags: bit 0 = vec (K%8==0 & aligned), bits 1..2 = scale_mode
// (0 = per-row, 1 = scalar per-tensor, 2 = 2D block scale with block_r=rowbytes>>16, block_k=rowbytes&0xffff).
// Params: (ptr w, ptr y, ptr scale, i32 rows, i32 k, i32 rowbytes)
brass::Function* build_dequant_mir(brass::Module& mod, std::uint32_t fmt, Dtype out_dt, std::uint8_t flags);

// Shared byte/quant decoding helpers reused by mir_quant_helpers and mir_gemv_q.
brass::Value* emit_s8_byte_to_f32(jit::gpu_mir::Ctx& c, brass::Value* byte_u32);
brass::Value* emit_fp8_e4m3_to_f32(jit::gpu_mir::Ctx& c, brass::Value* byte_u32);
brass::Value* emit_sel_word3(jit::gpu_mir::Ctx& c, brass::Value* widx,
                             brass::Value* w0, brass::Value* w1, brass::Value* w2);
brass::Value* emit_extract_byte(jit::gpu_mir::Ctx& c, brass::Value* word, brass::Value* bidx);

}  // namespace brotensor::kernels
