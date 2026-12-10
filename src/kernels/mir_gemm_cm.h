#pragma once

// 16x16x16 cooperative-matrix GEMM MIR builder (MirKind::GemmCm): six dtype
// mixes (f16, bf16, f16_c32, bf16_c32, f32a_w16, f32a_wbf16), four tile
// configs, TA/NB layouts, SCALE_A per-row power-of-two scaling, QB quantized
// weights (INT8/FP8/Q8_0/Q4_K/Q6_K), the DIRECT fragment epilogue and the
// shared-scratch general epilogue (STORE/ACCUM/GEGLU/SWIGLU + bias + LACT_*).
// It lowers to SPIR-V cooperative matrix, MSL simdgroup matrix and PTX wmma.

#include "../jit/gpu_mir_emit_detail.h"

#include <cstdint>

namespace brotensor::kernels {

struct GemmCmTile {
    std::uint32_t bm, bn, bk, wm, wn, wg;
};

constexpr GemmCmTile kGemmCmTiles[4] = {
    {256u, 128u, 32u, 64u, 64u, 256u},
    {128u, 128u, 32u, 64u, 64u, 128u},
    {128u,  64u, 32u, 64u, 32u, 128u},
    { 64u,  64u, 32u, 32u, 32u, 128u},
};

// Shared memory a tile declares, in bytes: the double-buffered A and B tiles
// in 16-byte chunks along their contiguous axis, padded a chunk per row (plus
// the FP8 decode table). A planner keeps a tile within gpu::Caps::shared_bytes.
constexpr std::uint32_t gemm_cm_shared_bytes(std::uint32_t cfg_idx, bool ta, bool nb, bool fp8) {
    const GemmCmTile& t = kGemmCmTiles[cfg_idx & 3u];
    const std::uint32_t a = ta ? t.bk * (t.bm / 8u + 1u) : t.bm * (t.bk / 8u + 1u);
    const std::uint32_t b = nb ? t.bk * (t.bn / 8u + 1u) : t.bn * (t.bk / 8u + 1u);
    return 2u * (a + b) * 16u + (fp8 ? 1024u : 0u);
}

// The convolution's B tile is always K-major (an im2col gather into rows of
// output pixels).
constexpr std::uint32_t conv_cm_shared_bytes(std::uint32_t cfg_idx) {
    return gemm_cm_shared_bytes(cfg_idx, false, true, false);
}

struct GemmCmSpec {
    Dtype dt_a = Dtype::FP16;
    Dtype dt_b = Dtype::FP16;
    Dtype dt_c = Dtype::FP16;
    std::uint32_t cfg_idx = 1;  // index into kGemmCmTiles (0..3)
    std::uint32_t epi = 0;      // EPI_*
    std::uint32_t act = 0;      // LACT_*
    std::uint32_t qb = 0;       // 0 or QF_*
    bool ta = false;
    bool nb = false;
    bool vec = true;
    bool direct = false;
    bool has_bias = false;
    bool scale_a = false;
    bool swizzle = false;       // 2D L2 slab swizzle (group_m = 4, disables krot; requires tm0==tn0==0)
    bool grouped = false;       // MoE grouped expert tiles: p[4] = tile_table (tiles, 3) i32 [e, m0, m_end]
};

// Params (18, or 19 with residual ptr at [6] when epi==EPI_RESIDUAL_ADD):
//   ptrs[0..5]: a, b, c, bias, scale, ascale [, residual]
//   ints[...]: m, n, k, lda, ldb, ldc, sa, sb, sc, half_n, tm0, tn0
brass::Function* build_gemm_cm_mir(brass::Module& mod, const GemmCmSpec& spec);

}  // namespace brotensor::kernels
