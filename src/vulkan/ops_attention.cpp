// Vulkan attention: the kernel dispatcher (detail/attention.h) behind
// gpu::flash, which the flash-attention ops in src/gpu/ops_attention_flash.cpp
// call. Scale 1 / sqrt(head_dim), a key mask is valid where > 0.5, and a
// query row without a valid key comes out zero. Design: docs/vulkan.md
// "Attention".

#include "detail/attention.h"
#include "detail/kernels.h"
#include "vk_autotune.h"
#include "vk_mir_cache.h"

#include <brotensor/detail/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

namespace {

std::atomic<int> g_override{0};
std::atomic<int> g_cm_bc{0}, g_cm_nsg{0};

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }
std::uint32_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }
bool is16(Dtype t) { return t == Dtype::FP16 || t == Dtype::BF16; }

// ─── kernel choice ──────────────────────────────────────────────────────────

constexpr int kCmMaxHd = 256;
constexpr int kRowsMaxLq = 1;   // decode rows kernel wins at Lq=1; coopmat shares K/V across Lq>=2

bool cm_eligible(DeviceCtx& d, const AttnProblem& p) {
    return d.info().coopmat_f16 && is16(p.dt) && p.hd <= kCmMaxHd && !p.maskpos &&
           p.mode != FA_MODE_LEN;
}

bool dense_eligible(const AttnProblem& p) {
    return p.mode == FA_MODE_ROWS && !p.causal && p.window <= 0 && p.softcap <= 0.0f && !p.maskpos;
}

enum class Path { Rows, Cm, Dense };

bool is_po2_cache_aliasing(const AttnProblem& p) noexcept {
    const std::size_t row_bytes = static_cast<std::size_t>(p.ldk) * esize(p.dt);
    return row_bytes >= 2048u && (row_bytes & (row_bytes - 1u)) == 0u && p.hq >= 8 && p.lq >= 2048;
}

struct CmCfg { std::uint32_t bc, nsg; };

CmCfg default_cm_cfg(const AttnProblem& p) {
    CmCfg c{static_cast<std::uint32_t>(g_cm_bc.load()), static_cast<std::uint32_t>(g_cm_nsg.load())};
    if (c.bc == 0) {
        if (p.lq <= 4 && p.hd <= 128) {
            c = {32, 1};
        } else {
            const double kv_bytes = 2.0 * p.lk * p.hkv * p.hd * 2.0;
            if (p.hd <= 96) {
                if (is_po2_cache_aliasing(p) || kv_bytes > 24.0 * 1024 * 1024) c = {32, 4};
                else c = {16, 2};
            } else if (p.hd <= 128) {
                c = {32, 4};
            } else {
                c = {16, 2};
            }
        }
    }
    if ((c.bc != 16 && c.bc != 32 && c.bc != 64) || (c.nsg != 1 && c.nsg != 2 && c.nsg != 4) ||
        c.nsg * 16 > 2 * c.bc) {
        fail(p.op, "fa_cm tile: bc in {16, 32, 64}, nsg in {1, 2, 4}, 16 nsg <= 2 bc");
    }
    return c;
}

AttnTuneCfg resolve_config(DeviceCtx& d, const AttnProblem& p) {
    AttnTuneCfg fb{};
    fb.nsplit_target = 80;
    if (p.nan_safe) {
        fb.path = 0;
        return fb;
    }
    const int ov = g_override.load(std::memory_order_relaxed);
    const bool cm_ok = cm_eligible(d, p);
    const bool dense_ok = dense_eligible(p);
    if (ov == 1) {
        fb.path = 0;
        return fb;
    }
    if (ov == 3 && dense_ok) {
        fb.path = 2;
        return fb;
    }
    if (ov == 2 && cm_ok) {
        const CmCfg c = default_cm_cfg(p);
        fb.path = 1; fb.bc = c.bc; fb.nsg = c.nsg;
        fb.head_swizzle = (g_cm_bc.load() == 0 && is_po2_cache_aliasing(p)) ? 1u : 0u;
        fb.nsplit_target = 160;
        return fb;
    }
    if (cm_ok && p.lq > kRowsMaxLq) {
        const CmCfg c = default_cm_cfg(p);
        fb.path = 1; fb.bc = c.bc; fb.nsg = c.nsg;
        fb.head_swizzle = (g_cm_bc.load() == 0 && is_po2_cache_aliasing(p)) ? 1u : 0u;
        fb.nsplit_target = 160;
    } else if (dense_ok && ((p.lq >= 64 && p.lk >= 64) || (p.hd > kCmMaxHd && p.lq > kRowsMaxLq))) {
        fb.path = 2;
        return fb;
    } else {
        fb.path = 0;
        fb.nsplit_target = 80;
    }
    if (ov == 0 && g_cm_bc.load() == 0 && fb.path != 2) {
        return autotune_attention(d, p, true, cm_ok, fb);
    }
    return fb;
}

Path choose(DeviceCtx& d, const AttnProblem& p) {
    if (p.nan_safe) return Path::Rows;
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov == 1) return Path::Rows;
    if (ov == 2 && cm_eligible(d, p)) return Path::Cm;
    if (ov == 3 && dense_eligible(p)) return Path::Dense;
    if (cm_eligible(d, p) && p.lq > kRowsMaxLq) return Path::Cm;
    if (dense_eligible(p) && p.lq >= 64 && p.lk >= 64) return Path::Dense;
    if (dense_eligible(p) && p.hd > kCmMaxHd && p.lq > kRowsMaxLq) return Path::Dense;
    return Path::Rows;
}

void combine(DeviceCtx& d, const AttnProblem& p, std::uint64_t part, std::uint64_t nsplit) {
    dt_code(p.dt, p.op);
    const MirKernel mk = mir_kernel(d, {MirKind::FaCombine, 0u, p.dt});
    const std::uint32_t entries = static_cast<std::uint32_t>(static_cast<long long>(p.lq) * p.hq);
    const std::uint64_t ptrs[] = {part, p.o};
    const std::int32_t ints[] = {static_cast<std::int32_t>(entries), static_cast<std::int32_t>(nsplit),
                                 static_cast<std::int32_t>(p.hd), static_cast<std::int32_t>(p.hq),
                                 static_cast<std::int32_t>(p.ldo)};
    mir_dispatch_args(d, mk, std::max<std::uint32_t>(1u, std::min<std::uint32_t>(65535u, entries)), ptrs, ints, {});
}

// FP32 partials for `nsplit` key splits: (lq * hq * nsplit) x (hd + 2).
Tensor partials(DeviceCtx& d, const AttnProblem& p, std::uint64_t nsplit) {
    const long long n = static_cast<long long>(p.lq) * p.hq * static_cast<long long>(nsplit) * (p.hd + 2);
    if (n > 0x7fffffffLL) fail(p.op, "attention partials too large");
    return Tensor::empty_on(::brotensor::Device::vulkan(d.index()), static_cast<int>(n), 1, Dtype::FP32);
}

void run_cm(DeviceCtx& d, const AttnProblem& p, const AttnTuneCfg& cfg) {
    const CmCfg c{cfg.bc, cfg.nsg};
    const std::uint32_t br = c.nsg * 16;
    const bool vec = p.hd % 8 == 0 && p.q % 16 == 0 && p.k % 16 == 0 && p.v % 16 == 0 && p.ldq % 8 == 0 &&
                     p.ldk % 8 == 0;
    const std::uint32_t nqb = static_cast<std::uint32_t>(cdiv(p.lq, br));
    const std::uint64_t wgs = static_cast<std::uint64_t>(nqb) * p.hq;
    const std::uint64_t nsplit_target = cfg.nsplit_target ? cfg.nsplit_target : 160u;
    std::uint64_t nsplit = 1;
    if (wgs < nsplit_target && p.lk > 16 * static_cast<int>(c.bc)) {
        nsplit = std::min<std::uint64_t>({cdiv(nsplit_target, wgs), cdiv(p.lk, 8 * c.bc), 64});
    }
    const std::uint64_t chunk = cdiv(cdiv(p.lk, nsplit), c.bc) * c.bc;
    nsplit = cdiv(p.lk, chunk);
    const bool split = nsplit > 1;
    const bool direct = !split && p.dt == Dtype::FP16 && p.hd % 16 == 0 && p.o % 16 == 0 && p.ldo % 8 == 0;
    const bool hsw = cfg.head_swizzle != 0u;
    const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) |
                             ((c.bc & 0xffu) << 16) |
                             ((static_cast<std::uint32_t>(p.mode) & 0x0fu) << 24);
    const std::uint8_t base_flags = static_cast<std::uint8_t>(
        (p.mask ? 1u : 0u) | (vec ? 2u : 0u) | (split ? 8u : 0u) |
        (hsw ? 16u : 0u) | (p.softcap > 0.0f ? 32u : 0u));
    auto kernel = [&](bool dir) -> MirKernel {
        const std::uint8_t flags = static_cast<std::uint8_t>(base_flags | (dir ? 4u : 0u));
        return mir_kernel(d, {MirKind::FaCm, op, p.dt, Dtype::FP32, static_cast<std::uint8_t>(c.nsg), Dtype::FP32, flags}, 32u);
    };
    Tensor part;
    std::uint64_t part_addr = 0;
    if (split) {
        part = partials(d, p, nsplit);
        part_addr = addr(part.data);
    }
    const std::uint64_t ptrs[] = {p.q, p.k, p.v, p.o, p.mask, p.aux, p.aux2, part_addr};
    const float flts[] = {
        static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd))),
        p.softcap,
    };
    const std::uint32_t full = direct ? static_cast<std::uint32_t>(p.lq) / br : 0;
    auto dispatch = [&](const MirKernel& mk, std::uint32_t b0, std::uint32_t n) {
        for (std::uint32_t s = 0; s < n; s += 65535) {
            const std::uint32_t nb = std::min<std::uint32_t>(65535, n - s);
            const std::int32_t ints[] = {
                p.lq, p.lk, p.ldq, p.ldk, p.ldo, p.hq / p.hkv, std::max(0, p.window),
                p.causal ? 1 : 0, p.nseq, static_cast<std::int32_t>(chunk), p.hq,
                static_cast<std::int32_t>(b0 + s), p.q_offset,
            };
            const std::uint32_t gx = hsw ? static_cast<std::uint32_t>(p.hq) : nb;
            const std::uint32_t gy = hsw ? nb : static_cast<std::uint32_t>(p.hq);
            mir_dispatch_args_3d(d, mk, gx, gy, static_cast<std::uint32_t>(nsplit), ptrs, ints, flts);
        }
    };
    if (full > 0) dispatch(kernel(true), 0, full);
    if (full < nqb) dispatch(kernel(false), full, nqb - full);
    if (split) combine(d, p, part_addr, nsplit);
}

// ─── FaRows (+ the split-key combine) ──────────────────────────────────────

void run_rows(DeviceCtx& d, const AttnProblem& p, std::uint64_t nsplit_target = 80) {
    const int group = p.hq / p.hkv;
    const int slots = (p.hd + 127) / 128;
    // Query heads per workgroup: the largest divisor of the group whose
    // queries fit the shared stage and whose accumulators stay in registers.
    int G = 1;
    for (int g = std::min(group, 16); g >= 1; --g) {
        if (group % g == 0 && g * slots <= 16 && g * p.hd <= 8192) { G = g; break; }
    }
    if (p.hd > 8192) fail(p.op, "head_dim above 8192");
    const std::uint64_t entries = static_cast<std::uint64_t>(p.lq) * (p.hq / G);
    const std::uint64_t target = nsplit_target ? nsplit_target : 80u;
    const std::uint64_t gran = entries <= 4u ? 64u : 128u;
    std::uint64_t nsplit = 1;
    if (entries < target && p.lk > static_cast<int>(gran)) {
        nsplit = std::min<std::uint64_t>({cdiv(target, entries), cdiv(p.lk, gran), 64});
    }
    std::uint64_t chunk = cdiv(cdiv(p.lk, nsplit), gran) * gran;
    nsplit = std::max<std::uint64_t>(1, cdiv(p.lk, chunk));
    if (p.lk == 0) chunk = gran;

    dt_code(p.dt, p.op);
    const bool vec = p.hd % 8 == 0 && p.k % 16 == 0 && p.v % 16 == 0 && p.ldk % 8 == 0 &&
                     (p.dt != Dtype::FP32 || p.ldk % 4 == 0);
    const bool split = nsplit > 1;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (p.mask != 0 ? 1u : 0u) | (split ? 2u : 0u) | (p.softcap > 0.0f ? 4u : 0u) |
        (vec ? 8u : 0u) | (p.maskpos ? 16u : 0u));
    const MirKernel mk = mir_kernel(
        d, {MirKind::FaRows, static_cast<std::uint32_t>(p.hd), p.dt, Dtype::FP32,
            static_cast<std::uint8_t>(G), Dtype::FP32, flags, static_cast<std::uint64_t>(p.mode)});
    Tensor part;
    std::uint64_t part_addr = 0;
    if (split) {
        part = partials(d, p, nsplit);
        part_addr = addr(part.data);
    }
    const std::uint64_t ptrs[] = {p.q, p.k, p.v, p.o, p.mask, p.aux, p.aux2, part_addr};
    const float flts[] = {static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd))), p.softcap};
    for (int r0 = 0; r0 < p.lq; r0 += 65535) {
        const std::int32_t ints[] = {
            static_cast<std::int32_t>(p.lq),
            static_cast<std::int32_t>(p.lk),
            static_cast<std::int32_t>(p.ldq),
            static_cast<std::int32_t>(p.ldk),
            static_cast<std::int32_t>(p.ldo),
            static_cast<std::int32_t>(group),
            static_cast<std::int32_t>(std::max(0, p.window)),
            p.causal ? 1 : 0,
            static_cast<std::int32_t>(p.nseq),
            static_cast<std::int32_t>(chunk),
            static_cast<std::int32_t>(p.hq),
            static_cast<std::int32_t>(r0),
            p.q_offset,
        };
        mir_dispatch_args_3d(
            d, mk, static_cast<std::uint32_t>(nsplit),
            static_cast<std::uint32_t>(std::min(65535, p.lq - r0)),
            static_cast<std::uint32_t>(p.hq / G), ptrs, ints, flts);
    }
    if (split) combine(d, p, part_addr, nsplit);
}

}  // namespace

void set_attention_override(int mode) { g_override.store(mode, std::memory_order_relaxed); }

void set_attention_cm_config(int bc, int nsg) {
    g_cm_bc.store(bc, std::memory_order_relaxed);
    g_cm_nsg.store(nsg, std::memory_order_relaxed);
}

const char* attention_path(DeviceCtx& d, const AttnProblem& p) {
    switch (choose(d, p)) {
        case Path::Cm: return "coopmat";
        case Path::Dense: return "dense";
        default: return "rows";
    }
}

void attention(DeviceCtx& d, const AttnProblem& p) {
    if (p.hq <= 0 || p.hkv <= 0 || p.hq % p.hkv != 0 || p.hd <= 0) fail(p.op, "bad head configuration");
    if (p.lq <= 0) return;
    // 32-bit element indices in the kernels (no buffer exceeds 4 GiB).
    auto fits = [](long long rows, long long ld) { return rows * ld < (1LL << 32); };
    if (!fits(p.lq, p.ldq) || !fits(p.lk, p.ldk) || !fits(p.lq, p.ldo)) fail(p.op, "operand above 4 GiB");
    const AttnTuneCfg cfg = resolve_config(d, p);
    switch (cfg.path) {
        case 1u: run_cm(d, p, cfg); break;
        case 2u: {
            AttnProblem q = p;
            q.dev = ::brotensor::Device::vulkan(d.index());
            ::brotensor::gpu::dense_attention(q);
            break;
        }
        default: run_rows(d, p, cfg.nsplit_target); break;
    }
}

void flash_entry(const AttnProblem& p) {
    attention(device(p.dev.index), p);
}



}  // namespace brotensor::detail::vulkan
