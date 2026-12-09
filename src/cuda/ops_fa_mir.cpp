#include "ops_fa_mir.h"

#include "cu_mir_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace brotensor::detail::cuda {

namespace {

constexpr std::uint64_t kMaxStaticSmemBytes = 49152u;

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

std::uint64_t cdiv64(std::uint64_t a, std::uint64_t b) {
    return (a + b - 1u) / b;
}

std::uint32_t pick_fa_rows_g(int hq, int hkv, int hd) {
    const std::uint32_t group = static_cast<std::uint32_t>(hq / hkv);
    const std::uint32_t hds = (static_cast<std::uint32_t>(hd) + 127u) / 128u;
    for (std::uint32_t g = std::min<std::uint32_t>(group, 16u); g >= 1u; --g) {
        if ((group % g) != 0u) continue;
        if (g * hds > 16u) continue;
        const std::uint64_t smem = (static_cast<std::uint64_t>(g) * hd +
                                    static_cast<std::uint64_t>(g) * 128u + 136u) * 4u;
        if (smem <= kMaxStaticSmemBytes) return g;
    }
    throw std::runtime_error("dispatch_fa_rows: head_dim exceeds MIR shared/register budget");
}

}  // namespace

void dispatch_fa_rows(FaMode mode, Dtype dt, const Device& dev,
                      const void* q, const void* k, const void* v, void* o,
                      const float* mask, const std::int32_t* aux, const std::int32_t* aux2,
                      int lq, int lk, int ldq, int ldk, int ldo,
                      int hq, int hkv, int hd,
                      int window, bool causal, bool maskpos, int nseq, int q_offset,
                      float softcap) {
    if (lq <= 0 || hq <= 0 || hd <= 0) return;

    const std::uint32_t gqa_g = pick_fa_rows_g(hq, hkv, hd);
    const std::uint32_t h_groups = static_cast<std::uint32_t>(hq) / gqa_g;
    const bool vec = (hd % 8 == 0) && (ldk % 8 == 0) && (addr(k) % 16u == 0u);

    const std::uint64_t yz = static_cast<std::uint64_t>(lq) * h_groups;
    std::uint32_t nsplit = 1u;
    int chunk = lk;
    // Decode (few query rows over few head groups) is a grid of yz blocks
    // walking every key: Qwen3-0.6B is 8 blocks on a 128-SM GPU. Split the
    // keys so the grid reaches ~256 blocks, down to kMinChunk keys a block;
    // FaCombine merges the partial softmax rows.
    constexpr std::uint64_t kMinChunk = 32u;
    if (lk >= 2 * static_cast<int>(kMinChunk) && lq <= 4 && yz < 64u) {
        const std::uint32_t target = std::max<std::uint32_t>(
            2u, std::min<std::uint32_t>(64u, 256u / std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(yz))));
        std::uint64_t raw = cdiv64(static_cast<std::uint64_t>(lk), target);
        raw = cdiv64(raw, 32u) * 32u;
        if (raw < kMinChunk) raw = kMinChunk;
        chunk = static_cast<int>(raw);
        nsplit = static_cast<std::uint32_t>(cdiv64(static_cast<std::uint64_t>(lk), static_cast<std::uint32_t>(chunk)));
    }
    const bool split = nsplit > 1u;

    Tensor part;
    if (split) {
        part = Tensor::empty_on(dev, static_cast<int>(static_cast<std::uint64_t>(lq) * hq * nsplit),
                                hd + 2, Dtype::FP32);
    }

    const std::uint8_t flags = static_cast<std::uint8_t>(
        (mask ? 1u : 0u) |
        (split ? 2u : 0u) |
        (softcap > 0.0f ? 4u : 0u) |
        (vec ? 8u : 0u) |
        (maskpos ? 16u : 0u));
    CUfunction fn = mir_function({MirKind::FaRows, static_cast<std::uint32_t>(hd), dt, Dtype::FP32,
                                  static_cast<std::uint8_t>(gqa_g), Dtype::FP32, flags,
                                  static_cast<std::uint64_t>(mode)});

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float flts[] = {scale, softcap};
    const int group = hq / hkv;
    for (int r0 = 0; r0 < lq; r0 += 65535) {
        const int row_chunk = std::min(65535, lq - r0);
        const std::uintptr_t ptrs[] = {
            addr(q), addr(k), addr(v), addr(o),
            mask ? addr(mask) : 0u,
            aux ? addr(aux) : 0u,
            aux2 ? addr(aux2) : 0u,
            split ? addr(part.data) : 0u,
        };
        const std::int32_t ints[] = {
            lq, lk, ldq, ldk, ldo, group, window, causal ? 1 : 0, nseq, chunk, hq, r0, q_offset,
        };
        mir_dispatch_args_3d(fn, nsplit, static_cast<std::uint32_t>(row_chunk), h_groups,
                             128u, ptrs, ints, flts);
    }

    if (split) {
        const std::uint32_t entries = static_cast<std::uint32_t>(lq) * static_cast<std::uint32_t>(hq);
        CUfunction cfn = mir_function({MirKind::FaCombine, 0u, dt, dt, 1u});
        const std::uintptr_t cptrs[] = {addr(part.data), addr(o)};
        const std::int32_t cints[] = {
            static_cast<std::int32_t>(entries), static_cast<std::int32_t>(nsplit), hd, hq, ldo,
        };
        const std::uint32_t cgx = std::max<std::uint32_t>(1u, std::min<std::uint32_t>(entries, 65535u));
        mir_dispatch_args_3d(cfn, cgx, 1u, 1u, 256u, cptrs, cints, {});
    }
}

}  // namespace brotensor::detail::cuda
