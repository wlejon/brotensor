#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include "../gpu/attention.h"
#include "../vulkan/shaders/op_codes.h"
#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "detail/cuda_check.h"
#include "gemm_mma.h"
#include "ops_fa_mir.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor {

void* cuda_current_stream();

namespace detail::cuda {

namespace {

constexpr float kPScale = 16384.0f;
constexpr std::size_t kBwdScoreBudget = std::size_t(8) << 20;

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

std::uint32_t grid_for(long long n, int block) {
    long long b = (n + block - 1) / block;
    if (b < 1) b = 1;
    return static_cast<std::uint32_t>(b);
}

int round8(int n) { return (n + 7) & ~7; }

template <typename T>
bool run_f32_gemm(const void* a, const void* b, float* c, int m, int n, int k, CUstream stream) {
    return mma_gemm::launch_f32out(static_cast<const T*>(a), static_cast<const T*>(b), c, m, n, k, stream);
}

bool launch_f32_gemm_dt(Dtype dt, const void* a, const void* b, float* c, int m, int n, int k, CUstream stream) {
    if (dt == Dtype::BF16) return run_f32_gemm<Bf16>(a, b, c, m, n, k, stream);
    return run_f32_gemm<Fp16>(a, b, c, m, n, k, stream);
}

bool tc_backward_dt(Dtype dt, const char* Q, const char* K, const char* V, const char* dO,
                    const float* mask, bool causal, char* dQ, char* dK, char* dV,
                    int Lq, int Lk, int ld, int nh, int hd, CUstream stream) {
    const int hdp = round8(hd), Lk_pad = round8(Lk);
    int rows = Lq;
    if (static_cast<std::size_t>(Lq) * Lk_pad > kBwdScoreBudget) {
        rows = static_cast<int>(kBwdScoreBudget / Lk_pad) / 128 * 128;
        if (rows < 128) rows = 128;
        if (rows > Lq) rows = Lq;
    }
    const int rows_pad = round8(rows);

    const Device cur_dev = Device::cuda(current_device());
    auto buf = [&](std::size_t n, Dtype d) {
        return Tensor::empty_on(cur_dev, static_cast<int>(n), 1, d);
    };
    const std::size_t kd = static_cast<std::size_t>(Lk_pad) * hdp;
    const std::size_t qd = static_cast<std::size_t>(rows_pad) * hdp;
    const std::size_t sc = static_cast<std::size_t>(rows) * Lk_pad;
    const std::size_t tc = static_cast<std::size_t>(Lk_pad) * rows_pad;

    Tensor Kh = buf(kd, dt), Vh = buf(kd, dt), KhT = buf(2 * kd, dt);
    Tensor Qh = buf(qd, dt), dOh = buf(qd, dt), QhT = buf(2 * qd, dt), dOhT = buf(qd, dt);
    Tensor Sb = buf(sc, Dtype::FP32), dPb = buf(sc, Dtype::FP32), dSb = buf(2 * sc, dt);
    Tensor dSTb = buf(2 * tc, dt), PTb = buf(tc, dt), stats = buf(static_cast<std::size_t>(rows) * 3, Dtype::FP32);
    Tensor dq32 = buf(qd, Dtype::FP32), dk32 = buf(kd, Dtype::FP32), dv32 = buf(kd, Dtype::FP32);
    Tensor tmp = buf(2 * kd, Dtype::FP32), bound = buf(1, Dtype::FP32);

    float* s = static_cast<float*>(Sb.data);
    float* dp = static_cast<float*>(dPb.data);
    float* tk = static_cast<float*>(tmp.data);
    float* tv = tk + kd;

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float scale_log2 = scale * 1.4426950408889634f;
    constexpr int CP = 256;
    const std::uint8_t cm_flags = static_cast<std::uint8_t>((causal ? 1u : 0u) | (mask ? 2u : 0u));

    CUfunction gather_fn = mir_function({MirKind::FaAux, 1u, dt, dt, 1u});
    CUfunction gather_t0 = mir_function({MirKind::FaAux, 2u, dt, dt, 1u, Dtype::FP32, 0u});
    CUfunction gather_t1 = mir_function({MirKind::FaAux, 2u, dt, dt, 1u, Dtype::FP32, 1u});
    CUfunction scatter_s = mir_function({MirKind::FaAux, 5u, dt, dt, 1u, Dtype::FP32, 1u});
    CUfunction scatter_n = mir_function({MirKind::FaAux, 5u, dt, dt, 1u, Dtype::FP32, 0u});
    CUfunction acc_s_1 = mir_function({MirKind::FaAux, 6u, Dtype::FP32, Dtype::FP32, 1u, Dtype::FP32, 3u});
    CUfunction acc_s_n = mir_function({MirKind::FaAux, 6u, Dtype::FP32, Dtype::FP32, 1u, Dtype::FP32, 1u});
    CUfunction acc_c_1 = mir_function({MirKind::FaAux, 6u, Dtype::FP32, Dtype::FP32, 1u, Dtype::FP32, 2u});
    CUfunction acc_c_n = mir_function({MirKind::FaAux, 6u, Dtype::FP32, Dtype::FP32, 1u, Dtype::FP32, 0u});
    CUfunction rstat_fn = mir_function({MirKind::FaAux, 7u, Dtype::FP32, Dtype::FP32, 1u, Dtype::FP32, cm_flags});
    CUfunction ds_fn = mir_function({MirKind::FaAux, 8u, dt, dt, 1u, Dtype::FP32, cm_flags});

    for (int h = 0; h < nh; ++h) {
        const int c0 = h * hd;
        mir_dispatch_args(gather_fn, grid_for(static_cast<long long>(kd), CP), CP,
                          std::array<std::uintptr_t, 2>{addr(K), addr(Kh.data)},
                          std::array<std::int32_t, 6>{ld, c0, Lk, hd, Lk_pad, hdp}, {});
        mir_dispatch_args(gather_fn, grid_for(static_cast<long long>(kd), CP), CP,
                          std::array<std::uintptr_t, 2>{addr(V), addr(Vh.data)},
                          std::array<std::int32_t, 6>{ld, c0, Lk, hd, Lk_pad, hdp}, {});
        mir_dispatch_args(gather_t1, grid_for(static_cast<long long>(kd), CP), CP,
                          std::array<std::uintptr_t, 2>{addr(K), addr(KhT.data)},
                          std::array<std::int32_t, 7>{ld, c0, Lk, hd, Lk_pad, hdp, 2 * Lk_pad}, {});

        for (int q0 = 0; q0 < Lq; q0 += rows) {
            const int m = Lq - q0 < rows ? Lq - q0 : rows;
            const int m_pad = round8(m);
            const std::size_t mo_bytes = static_cast<std::size_t>(q0) * ld * 2u;
            const long long mq = static_cast<long long>(m) * hdp;
            const long long mqT = static_cast<long long>(m_pad) * hdp;

            mir_dispatch_args(gather_fn, grid_for(mq, CP), CP,
                              std::array<std::uintptr_t, 2>{addr(Q + mo_bytes), addr(Qh.data)},
                              std::array<std::int32_t, 6>{ld, c0, m, hd, m, hdp}, {});
            mir_dispatch_args(gather_fn, grid_for(mq, CP), CP,
                              std::array<std::uintptr_t, 2>{addr(dO + mo_bytes), addr(dOh.data)},
                              std::array<std::int32_t, 6>{ld, c0, m, hd, m, hdp}, {});
            mir_dispatch_args(gather_t1, grid_for(mqT, CP), CP,
                              std::array<std::uintptr_t, 2>{addr(Q + mo_bytes), addr(QhT.data)},
                              std::array<std::int32_t, 7>{ld, c0, m, hd, m_pad, hdp, 2 * m_pad}, {});
            mir_dispatch_args(gather_t0, grid_for(mqT, CP), CP,
                              std::array<std::uintptr_t, 2>{addr(dO + mo_bytes), addr(dOhT.data)},
                              std::array<std::int32_t, 7>{ld, c0, m, hd, m_pad, hdp, m_pad}, {});

            if (!launch_f32_gemm_dt(dt, Qh.data, Kh.data, s, m, Lk_pad, hdp, stream)) return false;
            launch_f32_gemm_dt(dt, dOh.data, Vh.data, dp, m, Lk_pad, hdp, stream);
            BROTENSOR_CUDA_CHECK(memset_zero_async(bound.data, sizeof(unsigned int), stream));

            mir_dispatch_args(rstat_fn, static_cast<std::uint32_t>(m), 256u,
                              std::array<std::uintptr_t, 5>{addr(s), addr(dp), addr(mask), addr(stats.data), addr(bound.data)},
                              std::array<std::int32_t, 3>{Lk_pad, Lk, q0},
                              std::array<float, 2>{scale_log2, scale});
            mir_dispatch_args_3d(ds_fn, static_cast<std::uint32_t>((Lk_pad + 31) / 32),
                                 static_cast<std::uint32_t>((m_pad + 31) / 32), 1u, 256u,
                                 std::array<std::uintptr_t, 8>{addr(s), addr(dp), addr(stats.data), addr(bound.data),
                                                               addr(mask), addr(dSb.data), addr(dSTb.data), addr(PTb.data)},
                                 std::array<std::int32_t, 6>{Lk_pad, m, m_pad, Lk, Lk_pad, q0},
                                 std::array<float, 2>{scale_log2, scale});

            launch_f32_gemm_dt(dt, dSb.data, KhT.data, static_cast<float*>(dq32.data), m, hdp, 2 * Lk_pad, stream);
            mir_dispatch_args(scatter_s, grid_for(static_cast<long long>(m) * hd, CP), CP,
                              std::array<std::uintptr_t, 3>{addr(dq32.data), addr(dQ + mo_bytes), addr(bound.data)},
                              std::array<std::int32_t, 5>{hdp, m, hd, ld, c0}, {});

            const bool first = (q0 == 0);
            launch_f32_gemm_dt(dt, dSTb.data, QhT.data, tk, Lk_pad, hdp, 2 * m_pad, stream);
            launch_f32_gemm_dt(dt, PTb.data, dOhT.data, tv, Lk_pad, hdp, m_pad, stream);

            mir_dispatch_args(first ? acc_s_1 : acc_s_n, grid_for(static_cast<long long>(kd), CP), CP,
                              std::array<std::uintptr_t, 3>{addr(dk32.data), addr(tk), addr(bound.data)},
                              std::array<std::int32_t, 1>{static_cast<std::int32_t>(kd)},
                              std::array<float, 1>{1.0f});
            mir_dispatch_args(first ? acc_c_1 : acc_c_n, grid_for(static_cast<long long>(kd), CP), CP,
                              std::array<std::uintptr_t, 3>{addr(dv32.data), addr(tv), 0u},
                              std::array<std::int32_t, 1>{static_cast<std::int32_t>(kd)},
                              std::array<float, 1>{1.0f / kPScale});
        }

        const long long kh_n = static_cast<long long>(Lk) * hd;
        mir_dispatch_args(scatter_n, grid_for(kh_n, CP), CP,
                          std::array<std::uintptr_t, 3>{addr(dk32.data), addr(dK), 0u},
                          std::array<std::int32_t, 5>{hdp, Lk, hd, ld, c0}, {});
        mir_dispatch_args(scatter_n, grid_for(kh_n, CP), CP,
                          std::array<std::uintptr_t, 3>{addr(dv32.data), addr(dV), 0u},
                          std::array<std::int32_t, 5>{hdp, Lk, hd, ld, c0}, {});
    }
    return true;
}

// The tensor-core backward of one sequence block (16-bit operands).
bool tc_block(const gpu::FlashBwd& p, const float* mask, bool causal, std::size_t q_row, std::size_t k_row, int Lq,
              int Lk, CUstream stream) {
    const int D = p.heads * p.hd;
    const std::size_t qo = q_row * D * 2u;
    const std::size_t ko = k_row * D * 2u;
    auto in = [](std::uint64_t a, std::size_t o) { return reinterpret_cast<const char*>(a) + o; };
    auto out = [](std::uint64_t a, std::size_t o) { return reinterpret_cast<char*>(a) + o; };
    return tc_backward_dt(p.dt, in(p.q, qo), in(p.k, ko), in(p.v, ko), in(p.g, qo), mask, causal, out(p.dq, qo),
                          out(p.dk, ko), out(p.dv, ko), Lq, Lk, D, p.heads, p.hd, stream);
}

bool prefer_rows(const std::vector<std::int32_t>& cq, const std::vector<std::int32_t>& ck, int nh, int hd, bool causal) {
    if (const char* e = std::getenv("BROTENSOR_ATTN_BWD_PATH")) {
        if (e[0] == 'r') return true;
        if (e[0] == 't') return false;
    }
    const int npl = (hd + 31) / 32;
    if (npl > 8) return false;
    double rows_pairs = 0.0, tc_pairs = 0.0, blocks = 0.0;
    int max_q = 0, max_k = 0;
    for (std::size_t b = 0; b + 1 < cq.size(); ++b) {
        const double lq = cq[b + 1] - cq[b], lk = ck[b + 1] - ck[b];
        if (lq <= 0.0 || lk <= 0.0) continue;
        tc_pairs += lq * lk;
        rows_pairs += causal ? lq * (lq + 1.0) * 0.5 : lq * lk;
        blocks += 1.0;
        max_q = std::max(max_q, cq[b + 1] - cq[b]);
        max_k = std::max(max_k, ck[b + 1] - ck[b]);
    }
    const double c_rows = 0.26 + 0.1 * std::max(0, npl - 2);
    const double rows_ms = rows_pairs * nh * c_rows * 1e-6 + (2.0 * max_k + max_q) * 0.2e-3;
    const double tc_ms = std::max(tc_pairs * nh * (0.055 + 1e-4 * hd) * 1e-6, blocks * nh * 0.2);
    return rows_ms <= tc_ms;
}

}  // namespace

// gpu::flash_backward on CUDA devices: per-head tensor-core GEMMs (16-bit,
// heads packed back to back) where the cost model prefers them, else the
// FaBwd row kernels. A VARLEN table is read back to plan per sequence; a
// table the tensor-core path cannot take goes to FaBwd, which clamps it.
void flash_bwd_entry(const gpu::FlashBwd& p) {
    const int D = p.heads * p.hd;
    const bool h16 = p.dt == Dtype::FP16 || p.dt == Dtype::BF16;
    const bool packed_heads = p.ldq == D && p.ldk == D && p.ldg == D && p.ldq_out == D && p.ldk_out == D;
    CUstream stream = reinterpret_cast<CUstream>(cuda_current_stream());
    const auto* mask = reinterpret_cast<const float*>(static_cast<std::uintptr_t>(p.mask));

    if (h16 && packed_heads && p.mode == FA_MODE_ROWS) {
        if (!prefer_rows({0, p.lq}, {0, p.lk}, p.heads, p.hd, p.causal) &&
            tc_block(p, mask, p.causal, 0, 0, p.lq, p.lk, stream)) {
            return;
        }
    } else if (h16 && packed_heads && p.mode == FA_MODE_VARLEN && p.nseq > 0) {
        const int B = p.nseq;
        std::vector<std::int32_t> cq(B + 1), ck(B + 1);
        BROTENSOR_CUDA_CHECK(memcpy_d2h_async(cq.data(), reinterpret_cast<const void*>(p.aux),
                                              sizeof(std::int32_t) * (B + 1), stream));
        BROTENSOR_CUDA_CHECK(memcpy_d2h_async(ck.data(), reinterpret_cast<const void*>(p.aux2),
                                              sizeof(std::int32_t) * (B + 1), stream));
        BROTENSOR_CUDA_CHECK(drv::cuStreamSynchronize(stream));
        bool ok = cq[0] == 0 && ck[0] == 0 && cq[B] == p.lq && ck[B] == p.lk;
        for (int b = 0; b < B && ok; ++b) {
            const int lq = cq[b + 1] - cq[b], lk = ck[b + 1] - ck[b];
            ok = lq >= 0 && lk >= 0 && (!p.causal || lq == lk);
        }
        if (ok && !prefer_rows(cq, ck, p.heads, p.hd, p.causal)) {
            bool ran = false, refused = false;
            for (int b = 0; b < B && !refused; ++b) {
                const int lq = cq[b + 1] - cq[b], lk = ck[b + 1] - ck[b];
                if (lq == 0 || lk == 0) continue;
                if (tc_block(p, nullptr, p.causal, static_cast<std::size_t>(cq[b]), static_cast<std::size_t>(ck[b]),
                             lq, lk, stream))
                    ran = true;
                else
                    refused = true;
            }
            if (!refused) return;
            if (ran) throw std::runtime_error(std::string("brotensor: ") + p.op + ": tensor-core path refused mid-call");
        }
    }
    auto in = [](std::uint64_t a) { return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)); };
    auto out = [](std::uint64_t a) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(a)); };
    dispatch_fa_bwd(static_cast<FaMode>(p.mode), p.dt, p.dev, in(p.q), in(p.k), in(p.v), in(p.g), mask,
                    static_cast<const std::int32_t*>(in(p.aux)), static_cast<const std::int32_t*>(in(p.aux2)),
                    out(p.dq), out(p.dk), out(p.dv), p.lq, p.lk, p.ldq, p.ldk, p.ldg, p.ldk_out, p.heads, p.hd,
                    p.window, p.causal, p.nseq);
}

}  // namespace detail::cuda
}  // namespace brotensor
