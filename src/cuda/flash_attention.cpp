// gpu::flash on CUDA devices: the kernel choice behind the flash-attention
// ops of src/gpu/ops_attention_flash.cpp. In order:
//   * decode_gqa       FA_MODE_LEN, the grouped single-token decode;
//   * FaPackedMma      FA_MODE_PACKED, FP16 / BF16, hd 64, sm80;
//   * flash_fused      FP16 / BF16 FlashAttention-2 tiles (contiguous heads,
//                      no window / soft-cap, causal only when square), also
//                      for equal-length VARLEN batches;
//   * the FP32 hd-64 varlen kernel;
//   * per-head tensor-core GEMMs for non-causal 16-bit heads flash_fused
//                      does not take;
//   * FaRows (+ FaCombine split-K), everything else.

#include <brotensor/runtime.h>

#include "../gpu/attention.h"
#include "../kernels/op_codes.h"
#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "decode_gqa.h"
#include "detail/cuda_check.h"
#include "flash_fused_internal.h"
#include "fp16_internal.h"
#include "gemm_mma.h"
#include "ops_fa_mir.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace brotensor {

void* cuda_current_stream();

namespace detail::cuda {

bool flash_attention_varlen_f32_hd64(const float* Q, const float* K, const float* V,
                                     const int* cu_q, const int* cu_k, float* O,
                                     int total_q, int batch, int num_heads, int head_dim,
                                     bool causal, CUstream stream);

namespace {

using AttnProblem = ::brotensor::gpu::AttnProblem;

constexpr std::size_t kFaScoreBudget = std::size_t(32) << 20;
constexpr int kPkHd = 64;
constexpr int kPkBq = 64;
constexpr float kLog2e = 1.4426950408889634f;

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

template <typename T = void>
T* ptr(std::uint64_t a) noexcept {
    return reinterpret_cast<T*>(static_cast<std::uintptr_t>(a));
}

CUstream stream() {
    return reinterpret_cast<CUstream>(cuda_current_stream());
}

std::uint32_t grid_for(int n, int block) {
    int b = (n + block - 1) / block;
    if (b < 1) b = 1;
    return static_cast<std::uint32_t>(b);
}

bool fa_per_head_forward(const void* Q, const void* K, const void* V, const float* mask, void* O,
                         Dtype dt, int Lq, int Lk, int D, int num_heads, int hd,
                         CUstream stream) {
    const int hdp = (hd + 7) & ~7;
    const int Lk_pad = (Lk + 7) & ~7;
    const std::size_t esz = 2u;
    int rows = Lq;
    if (static_cast<std::size_t>(Lq) * Lk_pad > kFaScoreBudget) {
        rows = static_cast<int>(kFaScoreBudget / Lk_pad) / 128 * 128;
        if (rows < 128) rows = 128;
        if (rows > Lq) rows = Lq;
    }

    const Device dev = Device::cuda(current_device());
    Tensor Qh  = Tensor::empty_on(dev, Lq, hdp, dt);
    Tensor Kh  = Tensor::empty_on(dev, Lk_pad, hdp, dt);
    Tensor Vth = Tensor::empty_on(dev, hdp, Lk_pad, dt);
    Tensor Oh  = Tensor::empty_on(dev, Lq, hdp, dt);
    Tensor S   = Tensor::empty_on(dev, rows, Lk_pad, Dtype::FP32);
    Tensor P   = Tensor::empty_on(dev, rows, Lk_pad, dt);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    constexpr int CP = 256;
    CUfunction g_fn = mir_function({MirKind::FaAux, 1u, dt, dt, 1u});
    CUfunction gt_fn = mir_function({MirKind::FaAux, 2u, dt, dt, 1u, Dtype::FP32, 0u});
    CUfunction sc_fn = mir_function({MirKind::FaAux, 3u, dt, dt, 1u});
    CUfunction sm_fn = mir_function({MirKind::FaAux, 4u, dt, dt, 1u, Dtype::FP32,
                                     static_cast<std::uint8_t>(mask ? 1u : 0u)});

    for (int h = 0; h < num_heads; ++h) {
        const int off = h * hd;
        mir_dispatch_args(g_fn, grid_for(Lq * hdp, CP), CP,
                          std::array<std::uintptr_t, 2>{addr(Q), addr(Qh.data)},
                          std::array<std::int32_t, 6>{D, off, Lq, hd, Lq, hdp}, {});
        mir_dispatch_args(g_fn, grid_for(Lk_pad * hdp, CP), CP,
                          std::array<std::uintptr_t, 2>{addr(K), addr(Kh.data)},
                          std::array<std::int32_t, 6>{D, off, Lk, hd, Lk_pad, hdp}, {});
        mir_dispatch_args(gt_fn, grid_for(hdp * Lk_pad, CP), CP,
                          std::array<std::uintptr_t, 2>{addr(V), addr(Vth.data)},
                          std::array<std::int32_t, 7>{D, off, Lk, hd, Lk_pad, hdp, Lk_pad}, {});

        for (int q0 = 0; q0 < Lq; q0 += rows) {
            const int m = Lq - q0 < rows ? Lq - q0 : rows;
            const void* q_slice = static_cast<const char*>(Qh.data) + static_cast<std::size_t>(q0) * hdp * esz;
            void* o_slice = static_cast<char*>(Oh.data) + static_cast<std::size_t>(q0) * hdp * esz;

            if (dt == Dtype::BF16) {
                if (!mma_gemm::launch_f32out(static_cast<const Bf16*>(q_slice),
                                             static_cast<const Bf16*>(Kh.data),
                                             static_cast<float*>(S.data), m, Lk_pad, hdp, stream)) {
                    return false;
                }
                mir_dispatch_args(sm_fn, static_cast<std::uint32_t>(m), 256u,
                                  std::array<std::uintptr_t, 3>{addr(S.data), addr(P.data), addr(mask)},
                                  std::array<std::int32_t, 2>{Lk, Lk_pad}, std::array<float, 1>{scale});
                fp16_internal::launch_matmul_ABT(static_cast<const Bf16*>(P.data),
                                                 static_cast<const Bf16*>(Vth.data),
                                                 static_cast<Bf16*>(o_slice), m, hdp, Lk_pad);
            } else {
                if (!mma_gemm::launch_f32out(static_cast<const Fp16*>(q_slice),
                                             static_cast<const Fp16*>(Kh.data),
                                             static_cast<float*>(S.data), m, Lk_pad, hdp, stream)) {
                    return false;
                }
                mir_dispatch_args(sm_fn, static_cast<std::uint32_t>(m), 256u,
                                  std::array<std::uintptr_t, 3>{addr(S.data), addr(P.data), addr(mask)},
                                  std::array<std::int32_t, 2>{Lk, Lk_pad}, std::array<float, 1>{scale});
                fp16_internal::launch_matmul_ABT(static_cast<const Fp16*>(P.data),
                                                 static_cast<const Fp16*>(Vth.data),
                                                 static_cast<Fp16*>(o_slice), m, hdp, Lk_pad);
            }
        }
        mir_dispatch_args(sc_fn, grid_for(Lq * hd, CP), CP,
                          std::array<std::uintptr_t, 2>{addr(Oh.data), addr(O)},
                          std::array<std::int32_t, 5>{Lq, D, off, hd, hdp}, {});
    }
    return true;
}

void fused(const AttnProblem& p, int lq, int lk, bool causal, int batch) {
    if (p.dt == Dtype::BF16) {
        flash_fused::launch(ptr<const Bf16>(p.q), ptr<const Bf16>(p.k), ptr<const Bf16>(p.v),
                            ptr<const float>(p.mask), ptr<Bf16>(p.o), lq, lk, p.ldq, p.hq, p.hd, causal, stream(),
                            batch, p.hkv);
    } else {
        flash_fused::launch(ptr<const Fp16>(p.q), ptr<const Fp16>(p.k), ptr<const Fp16>(p.v),
                            ptr<const float>(p.mask), ptr<Fp16>(p.o), lq, lk, p.ldq, p.hq, p.hd, causal, stream(),
                            batch, p.hkv);
    }
}

void packed_mma(const AttnProblem& p) {
    CUfunction fn = mir_function({MirKind::FaPackedMma, 0u, p.dt, p.dt, 1u});
    const int hw = p.window > 0 ? p.window / 2 : -1;
    const float scale_log2 = kLog2e / std::sqrt(static_cast<float>(p.hd));
    const std::array<std::uintptr_t, 3> ptrs = {static_cast<std::uintptr_t>(p.q), static_cast<std::uintptr_t>(p.aux),
                                                static_cast<std::uintptr_t>(p.o)};
    const std::array<std::int32_t, 3> ints = {p.lq, p.hq, hw};
    const std::array<float, 1> flts = {scale_log2};
    mir_dispatch_args_3d(fn, static_cast<std::uint32_t>((p.lq + kPkBq - 1) / kPkBq),
                         static_cast<std::uint32_t>(p.hq), 1u, 128u, ptrs, ints, flts);
}

}  // namespace

void flash_entry(const AttnProblem& p) {
    const bool h16 = p.dt == Dtype::FP16 || p.dt == Dtype::BF16;
    // Heads packed back to back in Q / O and in K / V.
    const bool dense_rows = p.ldq == p.hq * p.hd && p.ldo == p.ldq && p.ldk == p.hkv * p.hd;
    const bool plain = p.window <= 0 && p.softcap <= 0.0f && !p.maskpos && !p.nan_safe;

    if (p.mode == FA_MODE_LEN && dense_rows && decode_gqa::supported(p.hd, p.hq / p.hkv)) {
        decode_gqa::launch(ptr(p.q), ptr(p.k), ptr(p.v), ptr<const std::int32_t>(p.aux), ptr(p.o), p.lk, p.hq,
                           p.hkv, p.hd, p.lq, p.dt == Dtype::BF16, stream());
        return;
    }
    if (p.mode == FA_MODE_PACKED && h16 && p.hd == kPkHd && p.ldq == 3 * p.hq * p.hd && p.ldo == p.hq * p.hd &&
        supports_sm80()) {
        packed_mma(p);
        return;
    }
    if (p.mode == FA_MODE_VARLEN && h16 && dense_rows && p.hq == p.hkv) {
        // One sequence, bidirectional: the plain problem.
        if (p.nseq == 1 && !p.causal &&
            (flash_fused::supported(p.hd) || static_cast<std::size_t>(p.lq) * p.lk >= (std::size_t(1) << 20))) {
            AttnProblem q = p;
            q.mode = FA_MODE_ROWS;
            q.aux = q.aux2 = 0;
            q.nseq = 0;
            return flash_entry(q);
        }
        // Equal-length sequences: one batched fused launch.
        if (p.nseq > 1 && flash_fused::supported(p.hd) && p.max_lq > 0 && p.max_lk > 0 &&
            static_cast<long long>(p.lq) == static_cast<long long>(p.nseq) * p.max_lq &&
            static_cast<long long>(p.lk) == static_cast<long long>(p.nseq) * p.max_lk && p.nseq <= 65535 &&
            (!p.causal || p.max_lq == p.max_lk)) {
            fused(p, p.max_lq, p.max_lk, p.causal, p.nseq);
            return;
        }
    }
    if (p.mode == FA_MODE_VARLEN && p.dt == Dtype::FP32 && dense_rows && p.hq == p.hkv &&
        flash_attention_varlen_f32_hd64(ptr<const float>(p.q), ptr<const float>(p.k), ptr<const float>(p.v),
                                        ptr<const int>(p.aux), ptr<const int>(p.aux2), ptr<float>(p.o), p.lq,
                                        p.nseq, p.hq, p.hd, p.causal, stream())) {
        return;
    }
    if (p.mode == FA_MODE_ROWS && h16 && dense_rows && plain) {
        const bool square_causal = p.q_offset == 0 && p.lq == p.lk;
        if (flash_fused::supported(p.hd) && (!p.causal || square_causal)) {
            fused(p, p.lq, p.lk, p.causal, 1);
            return;
        }
        if (!p.causal && p.hq == p.hkv &&
            fa_per_head_forward(ptr(p.q), ptr(p.k), ptr(p.v), ptr<const float>(p.mask), ptr(p.o), p.dt, p.lq,
                                p.lk, p.ldq, p.hq, p.hd, stream())) {
            return;
        }
    }
    dispatch_fa_rows(static_cast<FaMode>(p.mode), p.dt, p.dev, ptr(p.q), ptr(p.k), ptr(p.v), ptr(p.o),
                     ptr<const float>(p.mask), ptr<const std::int32_t>(p.aux), ptr<const std::int32_t>(p.aux2), p.lq,
                     p.lk, p.ldq, p.ldk, p.ldo, p.hq, p.hkv, p.hd, p.window, p.causal || p.mode == FA_MODE_LEN,
                     p.maskpos, p.nseq, p.q_offset, p.softcap);
}

}  // namespace detail::cuda

}  // namespace brotensor
