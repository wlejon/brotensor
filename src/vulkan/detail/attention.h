#pragma once

// The attention dispatcher behind gpu::flash on Vulkan (ops_attention.cpp),
// over the shared AttnProblem (src/gpu/attention.h).
// attention() picks
//   * fa_cm         FP16 / BF16, cooperative matrix, more than a few query rows;
//   * fa_rows       one query row per workgroup with split keys: decode, FP32,
//                   no cooperative matrix, soft-capping, masked-decode windows;
//   * the dense path  gpu::dense_attention, for unmasked-window, non-causal
//                   FP32 (or very wide heads).

#include "device.h"
#include "../../gpu/attention.h"

#include <brotensor/tensor.h>

#include <cstdint>

namespace brotensor::detail::vulkan {

using AttnProblem = ::brotensor::gpu::AttnProblem;

// Records the attention on `d`'s stream.
void attention(DeviceCtx& d, const AttnProblem& p);

// gpu::flash and gpu::flash_backward on Vulkan devices.
void flash_entry(const AttnProblem& p);
void flash_bwd_entry(const ::brotensor::gpu::FlashBwd& p);

// Which path attention() would take: "coopmat", "rows" or "dense".
const char* attention_path(DeviceCtx& d, const AttnProblem& p);

// Test / benchmark hooks, process-wide. Override: 0 = automatic, 1 = rows,
// 2 = coopmat when eligible, 3 = dense when eligible. Config: force the
// fa_cm tile (bc, nsg), (0, 0) = automatic.
void set_attention_override(int mode);
void set_attention_cm_config(int bc, int nsg);

// The flash-attention backward (ops_fa_bwd.cpp) picks fa_bwd_cm
// (cooperative matrix: FP16 / BF16, `coopmat_f16`, head width <= 128) or
// fa_bwd (FMA, everything else). Test / benchmark hooks: the override
// (0 = automatic, 1 = FMA, 2 = coopmat when eligible, 3 = coopmat without its
// clustered-layout fast path; process-wide) and the kernel the calling thread's last
// backward core ran: "coopmat", "fma" or "" (none yet / empty problem).
void set_fa_backward_override(int mode);
const char* fa_backward_last_path();

}  // namespace brotensor::detail::vulkan
