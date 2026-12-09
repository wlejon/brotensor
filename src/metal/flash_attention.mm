// gpu::flash on the Metal device: the kernel choice behind the flash-attention
// ops of src/gpu/ops_attention_flash.cpp. Bidirectional, unwindowed problems
// with one KV head per query head (or long ones with GQA) take the dense path
// (gpu::dense_attention, simdgroup GEMMs); everything else takes
// MirKind::FaRows, one query row per threadgroup with split keys and
// MirKind::FaCombine, sized to Apple's 32 KiB of threadgroup memory.

#include "mtl_mir_cache.h"

#include "../vulkan/shaders/op_codes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#import "internal.h"

namespace brotensor::detail::metal {

namespace {

constexpr std::uint64_t kMetalMaxSharedBytes = 32768u;

std::uint64_t cdiv_u64(std::uint64_t a, std::uint64_t b) { return (a + b - 1u) / b; }

const void* in(std::uint64_t a) { return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)); }

void fa_combine(const gpu::AttnProblem& p, const void* part, std::uint64_t nsplit) {
    const MirKernel mk = mir_kernel({MirKind::FaCombine, 0u, p.dt});
    const std::uint32_t entries = static_cast<std::uint32_t>(static_cast<long long>(p.lq) * p.hq);
    const void* ptrs[] = {part, in(p.o)};
    const std::int32_t ints[] = {
        static_cast<std::int32_t>(entries), static_cast<std::int32_t>(nsplit),
        p.hd, p.hq, p.ldo,
    };
    mir_dispatch_args(mk, std::max<std::uint32_t>(1u, std::min<std::uint32_t>(65535u, entries)),
                      p.op, ptrs, ints, {});
}

void fa_rows(const gpu::AttnProblem& p) {
    if (p.lq <= 0 || p.hq <= 0 || p.hd <= 0) return;
    const int group = p.hq / p.hkv;
    const int slots = (p.hd + 127) / 128;
    // Cap threadgroup memory strictly <= 32 KiB on Apple Metal:
    // (g * hd + g * 128 + 136) * 4 <= 32768 (and g * slots <= 16, g * hd <= 6144).
    int G = 1;
    for (int g = std::min(group, 16); g >= 1; --g) {
        const std::uint64_t sh_bytes =
            (static_cast<std::uint64_t>(g) * static_cast<std::uint64_t>(p.hd) +
             static_cast<std::uint64_t>(g) * 128u + 136u) * 4u;
        if (group % g == 0 && g * slots <= 16 && g * p.hd <= 6144 && sh_bytes <= kMetalMaxSharedBytes) {
            G = g;
            break;
        }
    }
    const std::uint64_t sh_bytes =
        (static_cast<std::uint64_t>(G) * static_cast<std::uint64_t>(p.hd) +
         static_cast<std::uint64_t>(G) * 128u + 136u) * 4u;
    if (slots > 16 || sh_bytes > kMetalMaxSharedBytes) {
        throw std::runtime_error(std::string("brotensor: ") + p.op +
                                 ": head_dim exceeds Metal 32 KiB threadgroup memory limit");
    }

    const std::uint64_t entries = static_cast<std::uint64_t>(p.lq) * static_cast<std::uint64_t>(p.hq / G);
    constexpr std::uint64_t kTarget = 80u;
    std::uint64_t nsplit = 1u;
    if (entries < kTarget && p.lk > 128) {
        nsplit = std::min<std::uint64_t>({cdiv_u64(kTarget, entries), cdiv_u64(p.lk, 128u), 64u});
    }
    std::uint64_t chunk = cdiv_u64(cdiv_u64(static_cast<std::uint64_t>(std::max(0, p.lk)), nsplit), 128u) * 128u;
    nsplit = std::max<std::uint64_t>(1u, cdiv_u64(static_cast<std::uint64_t>(std::max(0, p.lk)), std::max<std::uint64_t>(1u, chunk)));
    if (p.lk == 0) chunk = 128u;

    const bool vec = (p.hd % 8 == 0) && (p.k % 16u == 0u) && (p.ldk % 8 == 0);
    const bool split = nsplit > 1u;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (p.mask != 0 ? 1u : 0u) | (split ? 2u : 0u) | (p.softcap > 0.0f ? 4u : 0u) |
        (vec ? 8u : 0u) | (p.maskpos ? 16u : 0u));
    const MirKernel mk = mir_kernel(
        {MirKind::FaRows, static_cast<std::uint32_t>(p.hd), p.dt, Dtype::FP32,
         static_cast<std::uint8_t>(G), Dtype::FP32, flags, static_cast<std::uint64_t>(p.mode)});
    Tensor part;
    const void* part_ptr = nullptr;
    if (split) {
        const long long pn = static_cast<long long>(p.lq) * p.hq * static_cast<long long>(nsplit) * (p.hd + 2);
        if (pn > 0x7fffffffLL) {
            throw std::runtime_error(std::string("brotensor: ") + p.op + ": attention partials too large");
        }
        part = Tensor::empty_on(Device::Metal, static_cast<int>(pn), 1, Dtype::FP32);
        part_ptr = part.data;
    }
    const void* ptrs[] = {in(p.q), in(p.k), in(p.v), in(p.o), in(p.mask), in(p.aux), in(p.aux2), part_ptr};
    const float flts[] = {static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd))), p.softcap};
    for (int r0 = 0; r0 < p.lq; r0 += 65535) {
        const std::int32_t ints[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldo, group, std::max(0, p.window),
            p.causal ? 1 : 0, p.nseq, static_cast<std::int32_t>(chunk), p.hq, r0, p.q_offset,
        };
        mir_dispatch_args_3d(
            mk, static_cast<std::uint32_t>(nsplit),
            static_cast<std::uint32_t>(std::min(65535, p.lq - r0)),
            static_cast<std::uint32_t>(p.hq / G), p.op, ptrs, ints, flts);
    }
    if (split) fa_combine(p, part_ptr, nsplit);
}

}  // namespace

void flash_entry(const gpu::AttnProblem& p) {
    const bool dense_ok = p.mode == FA_MODE_ROWS && !p.causal && p.window <= 0 && p.softcap <= 0.0f &&
                          !p.maskpos && !p.nan_safe;
    if (dense_ok && (p.hq == p.hkv || (p.lq >= 64 && p.lk >= 64))) {
        gpu::dense_attention(p);
        return;
    }
    fa_rows(p);
}

} // namespace brotensor::detail::metal
