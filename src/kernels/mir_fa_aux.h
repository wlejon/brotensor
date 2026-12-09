#pragma once

// Auxiliary kernels of CUDA's flash-attention forward (flash_attention.cpp,
// flash_attention_fused.cpp): split combine, head gathers and scatters, and
// the FP32-score softmax of the per-head GEMM path.

#include "../jit/gpu_mir_emit_detail.h"

#include <cstdint>

namespace brotensor::kernels {

// op=0: fa_split_combine      (dt=FP16|BF16)
// op=1: fa_gather_head        (dt=FP16|BF16)
// op=2: fa_gather_head_T      (dt=FP16|BF16, flags&1=dup)
// op=3: fa_scatter_head       (dt=FP16|BF16)
// op=4: fa_softmax_rows_f32   (dt=FP16|BF16, flags&1=has_mask)
brass::Function* build_fa_aux_mir(brass::Module& mod, std::uint32_t op, Dtype dt, std::uint8_t flags);

}  // namespace brotensor::kernels
