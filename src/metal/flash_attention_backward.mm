// gpu::flash_backward on the Metal device: the two-pass MirKind::FaBwd
// (statistics + dQ query-major, then dK + dV key-major) behind the backward
// ops of src/gpu/ops_attention_flash_bwd.cpp, with tiles sized to Apple's
// 32 KiB of threadgroup memory.

#include "mtl_mir_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

#import "internal.h"

namespace brotensor::detail::metal {

namespace {

constexpr int kFaBwdMaxHd = 256;

struct FaBwdCfg {
    std::uint32_t nt, br, bc;
};

std::uint32_t fa_bwd_shared_bytes(Dtype dt, int hdp, FaBwdCfg c) {
    const std::uint32_t st4 = dt == Dtype::FP32 ? 16u : 8u;
    const std::uint32_t hs4 = static_cast<std::uint32_t>(hdp / 4 + 1);
    return 2u * (c.br + c.bc) * hs4 * st4 + 8u * c.br * c.bc + 4u * c.bc +
           4u * (c.nt * 2u + c.br * 4u) + 64u;
}

FaBwdCfg pick_fa_bwd_cfg(Dtype dt, int hdp, std::uint32_t max_shared) {
    static constexpr FaBwdCfg kConfigs[] = {
        {128, 32, 32},
        {128, 32, 16},
        {128, 16, 16},
        {128, 16,  8},
        { 32, 16,  8},
        { 32,  8,  8},
        {  8,  8,  4},
    };
    for (const FaBwdCfg& c : kConfigs) {
        if (fa_bwd_shared_bytes(dt, hdp, c) <= max_shared) return c;
    }
    return kConfigs[std::size(kConfigs) - 1];
}

std::uint64_t cdiv_u64(std::uint64_t a, std::uint64_t b) { return (a + b - 1u) / b; }

[[noreturn]] void fail(const char* op, const char* why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

const void* in(std::uint64_t a) { return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a)); }

}  // namespace

void flash_bwd_entry(const gpu::FlashBwd& p) {
    if (p.lq == 0 || p.lk == 0 || p.heads == 0 || p.hd == 0) return;
    if (p.hd > kFaBwdMaxHd) fail(p.op, "head_dim above 256 is not supported by MirKind::FaBwd");
    if (p.heads > 65535) fail(p.op, "too many heads");
    const long long nstat = static_cast<long long>(p.heads) * p.lq * 4;
    if (nstat > 0x7fffffffLL) fail(p.op, "problem too large");
    Tensor stats = Tensor::empty_on(Device::Metal, static_cast<int>(nstat), 1, Dtype::FP32);

    const std::uint32_t max_shared = std::min<std::uint32_t>(
        32768u, static_cast<std::uint32_t>([metal_impl::device() maxThreadgroupMemoryLength]));
    const int hdp = (p.hd + 31) / 32 * 32;
    const FaBwdCfg c = pick_fa_bwd_cfg(p.dt, hdp, max_shared);
    if (fa_bwd_shared_bytes(p.dt, hdp, c) > max_shared) fail(p.op, "tile exceeds Metal 32 KiB threadgroup memory limit");

    const std::uint32_t op = (static_cast<std::uint32_t>(p.hd) & 0xffffu) |
                             ((static_cast<std::uint32_t>(hdp) & 0xffffu) << 16);
    const std::uint64_t aux_geom = static_cast<std::uint64_t>(c.br & 0xffffu) |
                                   (static_cast<std::uint64_t>(c.bc & 0xffffu) << 16);
    auto kernel = [&](std::uint32_t pass) -> MirKernel {
        const std::uint8_t flags = static_cast<std::uint8_t>(
            (static_cast<std::uint32_t>(p.mode) & 0x0fu) |
            (p.mask != 0 ? 0x10u : 0u) |
            ((pass & 1u) << 5));
        return mir_kernel({MirKind::FaBwd, op, p.dt, Dtype::FP32,
                           static_cast<std::uint8_t>(c.nt), Dtype::FP32, flags, aux_geom});
    };

    const std::uint64_t nqb = cdiv_u64(static_cast<std::uint64_t>(p.lq), c.br);
    const std::uint64_t nkb = cdiv_u64(static_cast<std::uint64_t>(p.lk), c.bc);
    if (nqb > 65535u || nkb > 65535u) fail(p.op, "sequence too long for one dispatch");

    const float flts[] = {
        static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(p.hd))),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.hd))),
    };
    {
        const void* ptrs0[] = {in(p.q), in(p.k), in(p.v), in(p.g), in(p.mask), in(p.aux), in(p.aux2),
                               stats.data, in(p.dq), nullptr};
        const std::int32_t ints0[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldg, p.ldq_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq,
        };
        mir_dispatch_args_3d(kernel(0), static_cast<std::uint32_t>(nqb),
                             static_cast<std::uint32_t>(p.heads), 1u, p.op, ptrs0, ints0, flts);
    }
    {
        const void* ptrs1[] = {in(p.q), in(p.k), in(p.v), in(p.g), in(p.mask), in(p.aux), in(p.aux2),
                               stats.data, in(p.dk), in(p.dv)};
        const std::int32_t ints1[] = {
            p.lq, p.lk, p.ldq, p.ldk, p.ldg, p.ldk_out, std::max(0, p.window), p.causal ? 1 : 0, p.nseq,
        };
        mir_dispatch_args_3d(kernel(1), static_cast<std::uint32_t>(nkb),
                             static_cast<std::uint32_t>(p.heads), 1u, p.op, ptrs1, ints1, flts);
    }
}

}  // namespace brotensor::detail::metal
