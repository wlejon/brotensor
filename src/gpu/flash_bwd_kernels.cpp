// The flash-attention backward kernels, launched once over gpu::launch for
// every backend. Both are recompute-based (O is not read) with FP32 scores,
// softmax statistics, dP and dS and no atomics:
//   MirKind::FaBwdCm  cooperative matrix / simdgroup matrix / wmma tiles; FP16
//                     and BF16 (BF16 staged as FP16), head width up to 128.
//                     Three passes: the statistics, dQ query-major, dK / dV
//                     key-major.
//   MirKind::FaBwd    FMA tiles; any dtype, head width up to 256. Two passes:
//                     the statistics with dQ, then dK / dV.
// Tiles are fitted to gpu::Caps::shared_bytes.

#include "attention.h"
#include "launch.h"

#include "../kernels/mir_fa_bwd_cm.h"
#include "../kernels/mir_key.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace brotensor::gpu {

namespace {

using kernels::MirKey;
using kernels::MirKind;

constexpr int kCmMaxHd = 128;   // dK + dV accumulators of a 128-wide head fill the registers
constexpr int kFmaMaxHd = 256;

[[noreturn]] void fail_bwd(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

const void* ptr(std::uint64_t a) { return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)); }

// Softmax statistics, four FP32 values per (head, query row).
Tensor stats_for(const FlashBwd& p) {
    const long long n = static_cast<long long>(p.heads) * p.lq * 4;
    if (n > 0x7fffffffLL) fail_bwd(p.op, "problem too large");
    return Tensor::empty_on(p.dev, static_cast<int>(n), 1, Dtype::FP32);
}

bool degenerate(const FlashBwd& p) { return p.lq == 0 || p.lk == 0 || p.heads == 0 || p.hd == 0; }

// ─── FaBwdCm ────────────────────────────────────────────────────────────────

// Per pass (statistics, dQ, dK / dV): subgroups (16 own rows each), streamed
// rows per block, and whether the own rows' A fragments stay in registers.
struct CmCfg { std::uint32_t nsg[3], bn[3], areg[3]; };
constexpr std::uint32_t kCmPass[3] = {0u, 2u, 1u};

// Measured (docs/vulkan.md): 16-key / 16-query blocks; heads wider than 64
// take 4 subgroups everywhere, 32-key blocks for the statistics and A
// fragments from shared memory for dQ and dK / dV (in registers next to the
// 128-wide accumulators they spill). BF16 stages an FP16 copy beside its
// tiles, so its wide heads take 16-key statistics blocks and two subgroups
// for dQ and dK / dV. Each pass is then narrowed (16-row blocks, then two
// subgroups) until it fits the device's shared memory.
CmCfg pick_cm(const FlashBwd& p, std::uint32_t max_shared) {
    CmCfg c = p.hd <= 64                ? CmCfg{{2, 2, 4}, {16, 16, 16}, {1, 1, 1}}
              : p.dt == Dtype::BF16     ? CmCfg{{4, 2, 2}, {16, 16, 16}, {1, 0, 0}}
                                        : CmCfg{{4, 4, 4}, {32, 16, 16}, {1, 0, 0}};
    for (int i = 0; i < 3; ++i) {
        auto bytes = [&] {
            kernels::FaBwdCmSpec s;
            s.dt = p.dt;
            s.hd = static_cast<std::uint32_t>(p.hd);
            s.nsg = c.nsg[i];
            s.bn = c.bn[i];
            s.pass = kCmPass[i];
            s.areg = c.areg[i] != 0;
            return kernels::fa_bwd_cm_shared_bytes(s);
        };
        if (bytes() > max_shared) c.bn[i] = 16;
        if (bytes() > max_shared) c.nsg[i] = 2;
    }
    return c;
}

// ─── FaBwd ──────────────────────────────────────────────────────────────────

struct FmaCfg { std::uint32_t nt, br, bc; };

std::uint32_t fma_shared_bytes(Dtype dt, int hdp, FmaCfg c) {
    const std::uint32_t st4 = dt == Dtype::FP32 ? 16u : 8u;
    const std::uint32_t hs4 = static_cast<std::uint32_t>(hdp / 4 + 1);
    // Qs/Gs (BR*HS4), Ks/Vs (BC*HS4), Ps/Ds (2*BR*BC*4), kval (BC*4), s_ctrl + per-row scratch.
    return 2u * (c.br + c.bc) * hs4 * st4 + 8u * c.br * c.bc + 4u * c.bc + 4u * (c.nt * 2u + c.br * 4u) + 64u;
}

// The first tile from the measured starting point that fits the device's
// shared memory. Every entry satisfies BC%4==0, BR%4==0, CG=BC/4 pow2,
// RG=NT/CG | BR, DGK=RG | HDP and DGQ=NT/(BR/4) | HDP for every HDP that is a
// multiple of 32.
FmaCfg pick_fma(Dtype dt, int hdp, std::uint32_t max_shared) {
    static constexpr FmaCfg kConfigs[] = {
        {128, 32, 32}, {128, 32, 16}, {128, 16, 16}, {128, 16, 8}, {32, 16, 8}, {32, 8, 8}, {8, 8, 4},
    };
    std::size_t start = 0;
    if (dt != Dtype::FP32) {
        start = hdp <= 128 ? 0 : 1;
    } else {
        start = hdp <= 64 ? 0 : (hdp <= 128 ? 1 : 4);
    }
    for (std::size_t i = start; i < std::size(kConfigs); ++i) {
        if (fma_shared_bytes(dt, hdp, kConfigs[i]) <= max_shared) return kConfigs[i];
    }
    return kConfigs[std::size(kConfigs) - 1];
}

}  // namespace

bool flash_backward_cm(const FlashBwd& p, bool clustered) {
    if (p.dt == Dtype::FP32 || p.hd > kCmMaxHd) return false;
    std::uint32_t pin = 0;
    if (subgroup_lanes(p.dev, 32, pin) != 32) return false;
    if (degenerate(p)) return true;
    if (p.heads > 65535) fail_bwd(p.op, "too many heads");
    const Tensor stats = stats_for(p);
    const CmCfg c = pick_cm(p, caps(p.dev).shared_bytes);
    const bool vec = p.hd % 8 == 0 && p.q % 16 == 0 && p.k % 16 == 0 && p.v % 16 == 0 && p.g % 16 == 0 &&
                     p.ldq % 8 == 0 && p.ldk % 8 == 0 && p.ldg % 8 == 0;
    const float s2 = static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd)));
    const float s1 = static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd)));
    for (int i = 0; i < 3; ++i) {
        const std::uint32_t pass = kCmPass[i], nsg = c.nsg[i], bo = 16 * nsg;
        const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) | ((c.bn[i] & 0xffu) << 16) |
                                 ((static_cast<std::uint32_t>(p.mode) & 0x0fu) << 24) | ((pass & 0x03u) << 28);
        // flags: mask (1), vectorised loads (2), A in registers (4), no
        // clustered-layout fast path (8).
        const std::uint8_t flags = static_cast<std::uint8_t>((p.mask ? 1u : 0u) | (vec ? 2u : 0u) |
                                                             (c.areg[i] ? 4u : 0u) | (clustered ? 0u : 8u));
        const std::uint64_t n = cdiv(pass == 1 ? p.lk : p.lq, bo);
        if (n > 65535) fail_bwd(p.op, "sequence too long for one dispatch");
        Launch l;
        l.op = p.op;
        l.dev = p.dev;
        l.key = MirKey{MirKind::FaBwdCm, op, p.dt, Dtype::FP32, static_cast<std::uint8_t>(nsg), Dtype::FP32, flags};
        l.grid = {static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(p.heads), 1};
        l.subgroup = pin;
        launch(l, {ptr(p.q), ptr(p.k), ptr(p.v), ptr(p.g), ptr(p.mask), ptr(p.aux), ptr(p.aux2), stats.data,
                   ptr(pass == 2 ? p.dq : p.dk), ptr(p.dv), p.lq, p.lk, p.ldq, p.ldk, p.ldg,
                   pass == 1 ? p.ldk_out : p.ldq_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq, s2, s1});
    }
    return true;
}

void flash_backward_fma(const FlashBwd& p) {
    if (degenerate(p)) return;
    if (p.hd > kFmaMaxHd) fail_bwd(p.op, "head_dim above 256 is not supported by the flash backward");
    if (p.heads > 65535) fail_bwd(p.op, "too many heads");
    const Tensor stats = stats_for(p);
    const int hdp = (p.hd + 31) / 32 * 32;
    const FmaCfg c = pick_fma(p.dt, hdp, caps(p.dev).shared_bytes);
    const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) |
                             ((static_cast<std::uint32_t>(hdp) & 0xffffu) << 16);
    const std::uint64_t geom = static_cast<std::uint64_t>(c.br & 0xffffu) |
                               (static_cast<std::uint64_t>(c.bc & 0xffffu) << 16);
    const std::uint64_t nqb = cdiv(p.lq, c.br), nkb = cdiv(p.lk, c.bc);
    if (nqb > 65535 || nkb > 65535) fail_bwd(p.op, "sequence too long for one dispatch");
    const float s2 = static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd)));
    const float s1 = static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd)));
    // Pass 0: statistics + dQ, query-major; pass 1: dK and dV, key-major.
    for (std::uint32_t pass = 0; pass < 2; ++pass) {
        const std::uint8_t flags = static_cast<std::uint8_t>((static_cast<std::uint32_t>(p.mode) & 0x0fu) |
                                                             (p.mask != 0 ? 0x10u : 0u) | (pass << 5));
        Launch l;
        l.op = p.op;
        l.dev = p.dev;
        l.key = MirKey{MirKind::FaBwd, op, p.dt, Dtype::FP32, static_cast<std::uint8_t>(c.nt), Dtype::FP32, flags,
                       geom};
        l.grid = {static_cast<std::uint32_t>(pass == 0 ? nqb : nkb), static_cast<std::uint32_t>(p.heads), 1};
        launch(l, {ptr(p.q), ptr(p.k), ptr(p.v), ptr(p.g), ptr(p.mask), ptr(p.aux), ptr(p.aux2), stats.data,
                   ptr(pass == 0 ? p.dq : p.dk), pass == 0 ? nullptr : ptr(p.dv), p.lq, p.lk, p.ldq, p.ldk, p.ldg,
                   pass == 0 ? p.ldq_out : p.ldk_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq, s2, s1});
    }
}

}  // namespace brotensor::gpu
