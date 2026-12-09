#pragma once

// The key that names one compiled MIR kernel, shared by every GPU backend:
// which builder (MirKind) and the parameters it was built with. A backend
// compiles a key once per device (PTX, SPIR-V or MSL) and caches the result;
// build_mir() (mir_build.cpp) turns a key into the MIR function.

#include <brotensor/tensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace brass {
class Function;
class Module;
}  // namespace brass

namespace brotensor::kernels {

enum class MirKind : std::uint8_t {
    Unary,
    Binary,
    ActBwd,
    Bias,
    Cast,
    Glu,
    Rowvec,
    SumRows,
    ArgmaxRows,
    SumCols,
    Norm,
    Rope,
    FillBytes,
    Copy2d,
    Transpose,
    ScatterAdd,
    Gnorm,
    Bnorm,
    Sampler,
    Philox,
    Remap,
    Resample,
    ResampleBwd,
    Lstm,
    DeltaRule,
    Xent,
    Topk,
    SelectSample,
    SelectCounter,
    SelectCommit,
    SelectMd,
    Misc,
    Vision,
    Audio,
    Spectral,
    AttnAux,
    AttnBwd,
    FaCombine,
    AttnSoftmax,
    ConvDirect,
    GemmRowscale,
    WqRows,
    Dequant,
    Gemv,
    GemmSimt,
    ConvSimt,
    GemvQ,
    FaRows,
    FaBwd,
    FilteredLrelu,
    ConvAux,
    Dft64,
    // Cooperative-matrix kernels (VK_KHR_cooperative_matrix, Metal simdgroup matrices).
    GemmCm,
    ConvCm,
    FaCm,
    FaBwdCm,
    // Tensor-core kernels tuned for NVIDIA mma.sync / ldmatrix / cp.async.
    GemmMma,
    GemmSplitkReduce,
    GemmSkinny,
    LinearBwd,
    GemmMmaNn,
    GemmQuantMma,
    Conv2dInt8wMma,
    Int8QuantAux,
    Conv2dMma,
    Conv2dIgemmF32,
    DecodeGqa,
    FaFusedMma,
    FaPackedMma,
    FaVarlenF32,
    FaAux,
};

struct MirKey {
    MirKind kind = MirKind::Unary;
    std::uint32_t op = 0;
    Dtype dt0 = Dtype::FP32;
    Dtype dt1 = Dtype::FP32;
    std::uint8_t lanes = 1;
    Dtype dt2 = Dtype::FP32;
    std::uint8_t flags = 0;
    std::uint64_t aux = 0;

    bool operator==(const MirKey& o) const noexcept = default;
};

struct MirKeyHash {
    std::size_t operator()(const MirKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.kind);
        h = (h * 1315423911u) ^ k.op;
        h = (h * 1315423911u) ^ (static_cast<std::size_t>(k.dt0) << 16) ^
            (static_cast<std::size_t>(k.dt1) << 8) ^ static_cast<std::size_t>(k.dt2);
        h = (h * 1315423911u) ^ (static_cast<std::size_t>(k.lanes) << 8) ^ k.flags;
        h = (h * 1315423911u) ^ static_cast<std::size_t>(k.aux ^ (k.aux >> 32));
        return h;
    }
};

// MirKind::Norm's flags: which of the optional pointers (gamma, beta, xhat /
// second input, s0, s1) the kernel reads or writes.
struct NormMirFlags {
    bool has_g = false;
    bool has_b = false;
    bool has_xh = false;
    bool has_s0 = false;
    bool has_s1 = false;

    std::uint8_t pack() const noexcept {
        return static_cast<std::uint8_t>((has_g ? 1 : 0) | (has_b ? 2 : 0) | (has_xh ? 4 : 0) |
                                         (has_s0 ? 8 : 0) | (has_s1 ? 16 : 0));
    }
    static NormMirFlags unpack(std::uint8_t m) noexcept {
        return {(m & 1) != 0, (m & 2) != 0, (m & 4) != 0, (m & 8) != 0, (m & 16) != 0};
    }
};

// The MIR function a key names. Throws for a kind with no builder.
brass::Function* build_mir(brass::Module& mod, const MirKey& key);

// Threads per workgroup the kernel is built for, where the key decides it
// (SPIR-V and MSL bake it into the pipeline; CUDA passes it at launch).
std::uint32_t mir_block_size(const MirKey& key);

// ── Vector width of an elementwise / row kernel ──────────────────────────────
// 128-bit (4 x f32, 8 x f16/bf16), 64-bit (4 x f16/bf16) or scalar, by element
// count and the alignment of every pointer the kernel walks (0 = absent).

inline bool lanes_ptr_ok(std::uint64_t p, Dtype dt, int lanes) {
    if (p == 0) return true;
    const std::uint64_t req = static_cast<std::uint64_t>(lanes) * (dt == Dtype::FP32 ? 4u : 2u);
    return (p % req) == 0u;
}

inline int vec_lanes(Dtype dt, std::uint32_t n, std::uint64_t a0, std::uint64_t a1 = 0,
                     std::uint64_t a2 = 0, std::uint64_t a3 = 0) {
    const std::uint64_t m = a0 | a1 | a2 | a3;
    if (dt == Dtype::FP32) return (n % 4u == 0u && (m % 16u == 0u)) ? 4 : 1;
    if (n % 8u == 0u && (m % 16u == 0u)) return 8;
    if (n % 4u == 0u && (m % 8u == 0u)) return 4;
    return 1;
}

inline int vec_lanes_mixed(Dtype dt0, Dtype dt1, std::uint32_t n, std::uint64_t a0, std::uint64_t a1) {
    if (dt0 == dt1) return vec_lanes(dt0, n, a0, a1);
    const std::uint64_t m = a0 | a1;
    if (dt0 != Dtype::FP32 && dt1 != Dtype::FP32) {
        if (n % 8u == 0u && (m % 16u == 0u)) return 8;
        if (n % 4u == 0u && (m % 8u == 0u)) return 4;
        return 1;
    }
    if (n % 4u == 0u && lanes_ptr_ok(a0, dt0, 4) && lanes_ptr_ok(a1, dt1, 4)) return 4;
    return 1;
}

inline int vec_lanes_norm(Dtype dt_x, Dtype dt_y, Dtype dt_g, std::uint32_t d, std::uint64_t x,
                          std::uint64_t y, std::uint64_t g, std::uint64_t b, std::uint64_t xh,
                          std::uint64_t s0_mask) {
    const bool any_f32 = (dt_x == Dtype::FP32) || (dt_y == Dtype::FP32) ||
                         (g != 0 && dt_g == Dtype::FP32) || (b != 0 && dt_g == Dtype::FP32) ||
                         (s0_mask != 0);
    const int candidates[2] = {any_f32 ? 4 : 8, 4};
    for (int l : candidates) {
        if (d % static_cast<std::uint32_t>(l) != 0u) continue;
        if (lanes_ptr_ok(x, dt_x, l) && lanes_ptr_ok(y, dt_y, l) && lanes_ptr_ok(g, dt_g, l) &&
            lanes_ptr_ok(b, dt_g, l) && lanes_ptr_ok(xh, dt_x, l) && lanes_ptr_ok(s0_mask, Dtype::FP32, l)) {
            return l;
        }
    }
    return 1;
}

// A 2-D copy moves 16 bytes a lane when the width, both pitches (in
// elements) and both base addresses allow it.
inline int copy2d_lanes(int elem_bytes, std::uint32_t width, std::uint32_t src_pitch, std::uint32_t dst_pitch,
                        std::uint64_t src, std::uint64_t dst) {
    const std::uint32_t u = width | src_pitch | dst_pitch;
    if (((src | dst) % 16u) != 0u) return 1;
    if (elem_bytes == 4 && (u % 4u == 0u)) return 4;
    if (elem_bytes == 2 && (u % 8u == 0u)) return 8;
    return 1;
}

inline std::uint32_t groups_1d(std::uint32_t n_elems, int lanes, std::uint32_t block_x = 256) {
    const std::uint64_t nv = static_cast<std::uint64_t>(n_elems) / static_cast<std::uint64_t>(lanes);
    const std::uint64_t g = (nv + block_x - 1) / block_x;
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(1, std::min<std::uint64_t>(g, 65535)));
}

}  // namespace brotensor::kernels
