// Vulkan flash-attention backward: the kernels behind gpu::flash_backward,
// which the backward ops in src/gpu/ops_attention_flash_bwd.cpp call. Two
// kernels (docs/vulkan.md), both recompute-based (O is not read) with FP32
// scores, softmax statistics, dP and dS and no atomics: `MirKind::FaBwdCm`
// (cooperative matrix; FP16 / BF16, BF16 staged as FP16 as in the forward,
// head width up to 128) and `MirKind::FaBwd` (FMA; FP32, wider heads, devices
// without cooperative matrix, BROTENSOR_VK_NO_COOPMAT=1).

#include "detail/attention.h"
#include "detail/kernels.h"
#include "vk_mir_cache.h"
#include "../kernels/mir_fa_bwd_cm.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;
using ::brotensor::Tensor;
using BwdProblem = ::brotensor::gpu::FlashBwd;

namespace {

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

struct Cfg { std::uint32_t nt, br, bc; };

std::uint32_t fa_bwd_shared_bytes(Dtype dt, int hdp, Cfg c) {
    const std::uint32_t st4 = dt == Dtype::FP32 ? 16u : 8u;
    const std::uint32_t hs4 = static_cast<std::uint32_t>(hdp / 4 + 1);
    // Qs/Gs (BR*HS4), Ks/Vs (BC*HS4), Ps/Ds (2*BR*BC*4), kval (BC*4), s_ctrl + per-row scratch.
    return 2u * (c.br + c.bc) * hs4 * st4 + 8u * c.br * c.bc + 4u * c.bc +
           4u * (c.nt * 2u + c.br * 4u) + 64u;
}

// Tiles that keep Q, dO (br rows), K, V (bc rows), P and dS under the device's
// shared memory budget (the pipeline guard checks): the inputs are staged in
// their own encoding, so 16-bit tiles take half the room of FP32 ones.
Cfg pick(Dtype dt, int hdp, std::uint32_t max_shared) {
    // Every entry satisfies BC%4==0, BR%4==0, CG=BC/4 pow2, RG=NT/CG | BR,
    // DGK=RG | HDP, and DGQ=NT/(BR/4) | HDP for all HDP multiples of 32.
    static constexpr Cfg kConfigs[] = {
        {128, 32, 32},
        {128, 32, 16},
        {32,  16,  8},
        {8,    8,  4},
    };
    std::size_t start = 0;
    if (dt != Dtype::FP32) {
        start = hdp <= 128 ? 0 : 1;
    } else {
        start = hdp <= 64 ? 0 : (hdp <= 128 ? 1 : 2);
    }
    for (std::size_t i = start; i < std::size(kConfigs); ++i) {
        if (fa_bwd_shared_bytes(dt, hdp, kConfigs[i]) <= max_shared) return kConfigs[i];
    }
    return kConfigs[std::size(kConfigs) - 1];
}

constexpr int kMaxHd = 256;
constexpr int kCmMaxHd = 128;   // dK + dV accumulators of a 128-wide head fill the registers

std::atomic<int> g_override{0};
thread_local const char* t_last_path = "";

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

bool use_cm(DeviceCtx& d, const BwdProblem& p) {
    const bool eligible = d.info().coopmat_f16 && p.dt != Dtype::FP32 && p.hd <= kCmMaxHd;
    return g_override.load(std::memory_order_relaxed) != 1 && eligible;
}

// Override 3: the coopmat kernel without its clustered-layout fast path.
bool cm_agnostic() { return g_override.load(std::memory_order_relaxed) == 3; }

// fa_bwd_cm.comp tiles per dispatch (statistics, dQ, dK / dV): subgroups
// (16 own rows each), streamed rows per block, and whether the own rows' A
// fragments stay in registers (areg 0 / 1).
struct CmCfg { std::uint32_t nsg[3], bn[3], areg[3]; };

CmCfg pick_cm(const BwdProblem& p) {
    // Measured (docs/vulkan.md): 16-key / 16-query blocks; heads
    // wider than 64 take 4 subgroups everywhere, 32-key blocks for the
    // statistics and A fragments from shared memory for dQ and dK / dV (in
    // registers next to the 128-wide accumulators they spill). BF16 stages
    // an FP16 copy beside its tiles, so its wide heads take 16-key
    // statistics blocks and two subgroups for dQ and dK / dV to stay inside
    // 48 KiB of shared memory.
    if (p.hd <= 64) return CmCfg{{2, 2, 4}, {16, 16, 16}, {1, 1, 1}};
    if (p.dt == Dtype::BF16) return CmCfg{{4, 2, 2}, {16, 16, 16}, {1, 0, 0}};
    return CmCfg{{4, 4, 4}, {32, 16, 16}, {1, 0, 0}};
}

// The measured tiles, each pass narrowed (16-key blocks, then two subgroups)
// until its kernel fits the device's shared memory.
CmCfg fit_cm(const BwdProblem& p, std::uint32_t max_shared) {
    CmCfg c = pick_cm(p);
    constexpr std::uint32_t kPass[3] = {0u, 2u, 1u};
    for (int i = 0; i < 3; ++i) {
        auto bytes = [&] {
            kernels::FaBwdCmSpec s;
            s.dt = p.dt;
            s.hd = static_cast<std::uint32_t>(p.hd);
            s.nsg = c.nsg[i];
            s.bn = c.bn[i];
            s.pass = kPass[i];
            s.areg = c.areg[i] != 0;
            return kernels::fa_bwd_cm_shared_bytes(s);
        };
        if (bytes() > max_shared) c.bn[i] = 16;
        if (bytes() > max_shared) c.nsg[i] = 2;
    }
    return c;
}

// The statistics (pass 0), then dQ (pass 2, query-major) and dK / dV (pass
// 1, key-major), both reading them.
void run_cm(DeviceCtx& d, const BwdProblem& p, const Tensor& stats) {
    const CmCfg c = fit_cm(p, d.info().props.limits.maxComputeSharedMemorySize);
    const bool vec = p.hd % 8 == 0 && p.q % 16 == 0 && p.k % 16 == 0 && p.v % 16 == 0 && p.g % 16 == 0 &&
                     p.ldq % 8 == 0 && p.ldk % 8 == 0 && p.ldg % 8 == 0;
    const std::uint64_t stats_addr = addr(stats.data);
    const float flts[] = {
        static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd))),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd))),
    };
    for (std::uint32_t pass : {0u, 2u, 1u}) {
        const std::uint32_t i = pass == 0 ? 0 : pass == 2 ? 1 : 2;
        const std::uint32_t nsg = c.nsg[i], bn = c.bn[i], bo = 16 * nsg;
        const bool areg = c.areg[i] != 0;
        const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) |
                                 ((bn & 0xffu) << 16) |
                                 ((static_cast<std::uint32_t>(p.mode) & 0x0fu) << 24) |
                                 ((pass & 0x03u) << 28);
        const std::uint8_t flags = static_cast<std::uint8_t>(
            (p.mask ? 1u : 0u) | (vec ? 2u : 0u) | (areg ? 4u : 0u) | (cm_agnostic() ? 8u : 0u));
        const MirKernel mk = mir_kernel(
            d, {MirKind::FaBwdCm, op, p.dt, Dtype::FP32, static_cast<std::uint8_t>(nsg), Dtype::FP32, flags}, 32u);
        const std::uint64_t n = cdiv(pass == 1 ? p.lk : p.lq, bo);
        if (n > 65535) fail(p.op, "sequence too long for one dispatch");
        const std::uint64_t ptrs[] = {
            p.q, p.k, p.v, p.g, p.mask, p.aux, p.aux2, stats_addr,
            pass == 2 ? p.dq : p.dk, p.dv,
        };
        const std::int32_t ints[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldg, pass == 1 ? p.ldk_out : p.ldq_out,
            std::max(0, p.window), p.causal ? 1 : 0, p.nseq,
        };
        mir_dispatch_args_3d(d, mk, static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(p.heads), 1u,
                             ptrs, ints, flts);
    }
}

void core(DeviceCtx& d, const BwdProblem& p) {
    t_last_path = "";
    if (p.lq == 0 || p.lk == 0 || p.heads == 0 || p.hd == 0) return;
    if (p.hd > kMaxHd) fail(p.op, "head_dim above 256 is not supported on Vulkan");
    if (p.heads > 65535) fail(p.op, "too many heads");
    const long long nstat = static_cast<long long>(p.heads) * p.lq * 4;
    if (nstat > 0x7fffffffLL) fail(p.op, "problem too large");
    Tensor stats = Tensor::empty_on(::brotensor::Device::vulkan(d.index()), static_cast<int>(nstat), 1, Dtype::FP32);
    if (use_cm(d, p)) {
        t_last_path = "coopmat";
        run_cm(d, p, stats);
        return;
    }
    t_last_path = "fma";
    const int hdp = (p.hd + 31) / 32 * 32;
    const Cfg c = pick(p.dt, hdp, d.info().props.limits.maxComputeSharedMemorySize);
    const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) |
                             ((static_cast<std::uint32_t>(hdp) & 0xffffu) << 16);
    const std::uint64_t aux_geom = static_cast<std::uint64_t>(c.br & 0xffffu) |
                                   (static_cast<std::uint64_t>(c.bc & 0xffffu) << 16);
    auto kernel = [&](std::uint32_t pass) -> MirKernel {
        const std::uint8_t flags = static_cast<std::uint8_t>(
            (static_cast<std::uint32_t>(p.mode) & 0x0fu) |
            (p.mask != 0 ? 0x10u : 0u) |
            ((pass & 1u) << 5));
        return mir_kernel(d, {MirKind::FaBwd, op, p.dt, Dtype::FP32,
                              static_cast<std::uint8_t>(c.nt), Dtype::FP32, flags, aux_geom});
    };
    const std::uint64_t nqb = cdiv(p.lq, c.br);
    const std::uint64_t nkb = cdiv(p.lk, c.bc);
    if (nqb > 65535 || nkb > 65535) fail(p.op, "sequence too long for one dispatch");
    const std::uint64_t stats_addr = addr(stats.data);
    const float flts[] = {
        static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd))),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd))),
    };
    // Pass 0: statistics + dQ, query-major.
    {
        const std::uint64_t ptrs0[] = {p.q, p.k, p.v, p.g, p.mask, p.aux, p.aux2, stats_addr, p.dq, 0ull};
        const std::int32_t ints0[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldg, p.ldq_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq,
        };
        mir_dispatch_args_3d(
            d, kernel(0), static_cast<std::uint32_t>(nqb), static_cast<std::uint32_t>(p.heads), 1u,
            ptrs0, ints0, flts);
    }
    // Pass 1: dK, dV, key-major.
    {
        const std::uint64_t ptrs1[] = {p.q, p.k, p.v, p.g, p.mask, p.aux, p.aux2, stats_addr, p.dk, p.dv};
        const std::int32_t ints1[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldg, p.ldk_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq,
        };
        mir_dispatch_args_3d(
            d, kernel(1), static_cast<std::uint32_t>(nkb), static_cast<std::uint32_t>(p.heads), 1u,
            ptrs1, ints1, flts);
    }
}

}  // namespace

void flash_bwd_entry(const BwdProblem& p) {
    core(device(p.dev.index), p);
}

void set_fa_backward_override(int mode) { g_override.store(mode, std::memory_order_relaxed); }
const char* fa_backward_last_path() { return t_last_path; }

}  // namespace brotensor::detail::vulkan
