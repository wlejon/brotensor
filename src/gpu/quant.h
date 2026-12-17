#pragma once

// Quantised-weight linears written once over the MIR kernels every GPU
// backend builds: Y(B, out) = X(B, k) dequant(W)(rows, k)^T (+ bias) then the
// linear epilogue, for the GGUF block formats (Q8_0, Q4_K, Q6_K) and the
// per-row INT8 / FP8 E4M3 formats. A few rows run the GemvQ kernel (each W
// row decoded once in registers against up to 8 rows of X); a backend
// registers a QuantFn for its prefill kernel (CUDA tensor-core MMA, Vulkan
// cooperative matrix, Metal simdgroup matrix), and a problem it declines
// dequantises W to FP16 once and runs the dense GEMM.

#include "launch.h"

#include <cstdint>

namespace brotensor::gpu {

struct QuantLinear {
    const char* op = "quant_linear";
    Device dev = Device::CPU;
    int fmt = 0;                  // QF_* (op_codes.h)
    const void* w = nullptr;      // rows of rowbytes bytes
    const void* scale = nullptr;  // FP32 scales (INT8 / FP8), else null
    std::uint8_t scale_mode = 0;  // 0 = per-row (out,1), 1 = scalar (1,1), 2 = 2D block
    std::uint16_t block_r = 0;    // block height when scale_mode == 2
    std::uint16_t block_k = 0;    // block width when scale_mode == 2
    int rows = 0, k = 0;
    std::uint32_t rowbytes = 0;
    const void* x = nullptr;      // (b, k) FP16 or BF16, row pitch ldx
    Dtype dt = Dtype::FP16;
    int b = 0, ldx = 0;
    const void* bias = nullptr;   // rows elements of dt, or null
    void* y = nullptr;            // (b, rows, or rows / 2 for the GLUs), pitch ldy
    int ldy = 0;
    int act = 0, epi = 0;         // LACT_*, EPI_*
    // grouped: the INT32 (expert, first row, end row) table of `tiles` row
    // tiles of kGroupedTileRows; w holds the experts' `rows` rows back to back
    const void* tile_table = nullptr;
    int tiles = 0;
};

// A backend's prefill kernel: false when it has none for the problem.
using QuantFn = bool (*)(const QuantLinear& q);
void register_quant(DeviceType type, QuantFn fn);
QuantFn quant_entry(Device dev);

// A backend's grouped expert GEMM (moe_linear's prefill path), y(row) = x(row)
// @ W_e^T for each tile's rows: false when it has none for the format; with
// x null it only answers.
inline constexpr int kGroupedTileRows = 64;
void register_quant_grouped(DeviceType type, QuantFn fn);
QuantFn quant_grouped_entry(Device dev);

// moe_linear through the grouped GEMM (q: the experts' weight, rows one
// expert's): the pairs sorted by expert, their rows gathered, multiplied a
// tile at a time, and put back in pair order into Y (sized by the caller).
// False, having done nothing, when the backend has no grouped GEMM for q.
bool moe_linear_grouped(QuantLinear q, int experts, const Tensor& Idx, const Tensor& X, bool swiglu, Tensor& Y);

// The QuantLinear for W (and its per-row scales for INT8 / FP8): format,
// shape and row bytes checked; the activation fields are left to the caller.
QuantLinear quant_weight(const Tensor& W, const Tensor* scales, const char* op);

void quant_linear(const QuantLinear& q);

// W dequantised to `out_dt` (FP16 / BF16 / FP32), (rows, k) contiguous at y.
void dequant(const QuantLinear& q, void* y, Dtype out_dt = Dtype::FP16);

}  // namespace brotensor::gpu
