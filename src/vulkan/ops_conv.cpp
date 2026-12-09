// Vulkan's gpu::conv2d entry: the implicit GEMM through cooperative matrix
// for FP16 / BF16 (and FP16 activations over INT8 weights, decoded in the A
// tiles), a SIMT implicit GEMM for FP32 and devices without it; narrow
// convolutions (fewer than 16 output channels per group or K < 16) fall to
// the shared direct kernel. conv2d(DeviceCtx&, Conv2dArgs) is the internal
// form the resblock, audio and INT8 ops call. The convolution ops are
// src/gpu/ops_conv.cpp. Design: docs/vulkan.md "Convolution".

#include "detail/kernels.h"
#include "detail/quant.h"
#include "detail/spatial.h"
#include "vk_mir_cache.h"

#include "../gpu/common.h"
#include "../gpu/conv.h"

#include <algorithm>
#include <cstdint>

namespace brotensor::detail::vulkan {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

namespace {

// Cooperative-matrix tiles (indices into kernels::kGemmCmTiles: 0=256x128, 2=128x64, 3=64x64).
struct CmCfg { std::uint32_t cfg_idx, bm, bn; };
constexpr CmCfg kCmCfgs[] = {
    {0u, 256, 128},
    {2u, 128, 64},
    {3u, 64, 64},
};
struct SimtCfg { std::uint32_t bm, bn, bk, tm, tn; };
constexpr SimtCfg kSimtCfgs[] = {
    {128, 128, 16, 8, 8},
    {64, 64, 16, 4, 4},
};

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

std::uint32_t esize(Dtype t) { return t == Dtype::FP32 ? 4u : 2u; }

// Tile choice on (M = Cg_out, N = H_out W_out, Z = images * groups),
// measured on the VAE / U-Net shapes (docs/vulkan.md "Convolution"): the
// implicit GEMM is bound by gathering B, so the winners are the tiles with
// the fewest B chunks per thread: 256x128 (8 subgroups of 64x64, 25-28 TF/s)
// when M fills 256-row tiles and there are >= 48 of them, 128x64 (4 of
// 64x32, 20-22 TF/s) when M fills 128-row tiles, else 64x64. A tile row
// more than 10% empty loses more than the bigger tile gains.
const CmCfg& pick_cm(std::uint64_t m, std::uint64_t n, std::uint64_t z) {
    auto fill = [&](std::uint64_t bm) { return double(m) / double(cdiv(m, bm) * bm); };
    if (m >= 256 && fill(256) >= 0.9 && cdiv(m, 256) * cdiv(n, 128) * z >= 48) return kCmCfgs[0];
    if (m >= 128 && fill(128) >= 0.9) return kCmCfgs[1];
    return kCmCfgs[2];
}

int cgo(const gpu::Conv2d& p) { return p.cout / p.groups; }
int kdim(const gpu::Conv2d& p) { return p.cin / p.groups * p.kh * p.kw; }

bool implicit_gemm_ok(const gpu::Conv2d& p) {
    return gpu::conv_override() != 2 && cgo(p) >= 16 && kdim(p) >= 16;
}

bool coopmat_ok(DeviceCtx& d, const gpu::Conv2d& p) {
    return implicit_gemm_ok(p) && gpu::conv_override() == 0 && d.info().coopmat_f16 && p.dt != Dtype::FP32;
}

std::uint64_t geometry_key(const gpu::Conv2d& p) {
    return (static_cast<std::uint64_t>(p.kh & 0xff) << 0) | (static_cast<std::uint64_t>(p.kw & 0xff) << 8) |
           (static_cast<std::uint64_t>(p.sh & 0xff) << 16) | (static_cast<std::uint64_t>(p.sw & 0xff) << 24) |
           (static_cast<std::uint64_t>(p.ph & 0xff) << 32) | (static_cast<std::uint64_t>(p.pw & 0xff) << 40) |
           (static_cast<std::uint64_t>(p.dh & 0xff) << 48) | (static_cast<std::uint64_t>(p.dw & 0xff) << 56);
}

void conv_coopmat(DeviceCtx& d, const gpu::Conv2d& p) {
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(cgo(p));
    const std::uint32_t K = static_cast<std::uint32_t>(kdim(p));
    const CmCfg& c = pick_cm(M, P, std::uint64_t(p.n) * p.groups);
    const std::uint64_t x = addr(p.x), w = addr(p.w), y = addr(p.y), bias = addr(p.bias);
    const bool avec = p.scale ? w % 8 == 0 && K % 8 == 0 : w % 16 == 0 && K % 8 == 0;
    const bool rowch = p.wo % 8 == 0;
    std::uint32_t bvec = 0;
    if (p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 && (p.h * p.wd) % 8 == 0 &&
        x % 16 == 0) {
        bvec = 1;
    } else if (p.sw == 1 && rowch && p.wd % 8 == 0 && x % 16 == 0) {
        bvec = 2;
    }
    const bool direct_ok = p.dt == Dtype::FP16 && P % 8 == 0 && y % 16 == 0 &&
                           (bias == 0 || (bias % 16 == 0 && (p.groups == 1 || M % 8 == 0)));
    const std::uint32_t qa = p.scale ? static_cast<std::uint32_t>(QF_INT8) : 0u;
    const std::uint32_t op = (c.cfg_idx & 3u) | ((static_cast<std::uint32_t>(p.act) & 0x0fu) << 4) |
                             ((bvec & 3u) << 8) | ((qa & 0x0fu) << 12);
    const std::uint8_t base_flags = static_cast<std::uint8_t>(
        (avec ? 1u : 0u) | (bias ? 4u : 0u) | (rowch ? 8u : 0u) | (p.accum ? 16u : 0u));
    auto kernel = [&](bool direct) -> MirKernel {
        const std::uint8_t flags = static_cast<std::uint8_t>(base_flags | (direct ? 2u : 0u));
        return mir_kernel(d, {MirKind::ConvCm, op, p.dt, Dtype::FP32, 1, Dtype::FP32, flags, geometry_key(p)}, 32u);
    };
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv(P, c.bn));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv(M, c.bm));
    const std::uint32_t fx = direct_ok ? P / c.bn : 0, fy = direct_ok ? M / c.bm : 0;
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        const std::uint64_t ptrs[] = {
            x + std::uint64_t(i0) * p.cin * p.h * p.wd * 2u,
            w,
            y + std::uint64_t(i0) * p.cout * P * 2u,
            bias,
            addr(p.scale),
        };
        const std::uint32_t gz = static_cast<std::uint32_t>(ni * p.groups);
        auto run = [&](const MirKernel& mk, std::uint32_t tm0, std::uint32_t tn0, std::uint32_t dx, std::uint32_t dy) {
            const std::int32_t ints[] = {
                static_cast<std::int32_t>(M), static_cast<std::int32_t>(P), static_cast<std::int32_t>(K),
                p.h, p.wd, p.wo, p.cin, p.cout, p.groups,
                static_cast<std::int32_t>(tm0), static_cast<std::int32_t>(tn0),
            };
            mir_dispatch_args_3d(d, mk, dx, dy, gz, ptrs, ints, {});
        };
        if (fx > 0 && fy > 0) {
            run(kernel(true), 0u, 0u, fx, fy);
            if (fx < gx) run(kernel(false), 0u, fx, gx - fx, gy);
            if (fy < gy) run(kernel(false), fy, 0u, fx, gy - fy);
        } else {
            run(kernel(false), 0u, 0u, gx, gy);
        }
    }
}

void conv_simt(DeviceCtx& d, const gpu::Conv2d& p) {
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(cgo(p));
    const std::uint64_t tiles_big = cdiv(M, kSimtCfgs[0].bm) * cdiv(P, kSimtCfgs[0].bn) * std::uint64_t(p.n) * p.groups;
    const SimtCfg& c = tiles_big >= 160 ? kSimtCfgs[0] : kSimtCfgs[1];
    const std::uint8_t flags = static_cast<std::uint8_t>(
        ((c.bm == 128) ? 1u : 0u) | (p.accum ? 2u : 0u) | (p.bias ? 4u : 0u));
    const MirKernel mk = mir_kernel(d, {MirKind::ConvSimt, static_cast<std::uint32_t>(p.act) & 0x0fu,
                                        p.dt, Dtype::FP32, 1, Dtype::FP32, flags, geometry_key(p)});
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv(P, c.bn));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv(M, c.bm));
    const std::uint32_t es = esize(p.dt);
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        const std::uint64_t ptrs[] = {
            addr(p.x) + std::uint64_t(i0) * p.cin * p.h * p.wd * es,
            addr(p.w),
            addr(p.y) + std::uint64_t(i0) * p.cout * P * es,
            addr(p.bias),
        };
        const std::int32_t ints[] = {
            static_cast<std::int32_t>(M), static_cast<std::int32_t>(P), kdim(p),
            p.h, p.wd, p.wo, p.cin, p.cout, p.groups,
        };
        mir_dispatch_args_3d(d, mk, gx, gy, static_cast<std::uint32_t>(ni * p.groups), ptrs, ints, {});
    }
}

bool fits_grid(const gpu::Conv2d& p, std::uint32_t bm, std::uint32_t bn) {
    return cdiv(std::uint64_t(p.ho) * p.wo, bn) <= 65535 && cdiv(cgo(p), bm) <= 65535;
}

gpu::Conv2d problem(DeviceCtx& d, const Conv2dArgs& a) {
    gpu::Conv2d p;
    p.op = a.op;
    p.dev = Device::vulkan(d.index());
    p.dt = a.dt;
    p.x = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.x));
    p.w = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.w));
    p.y = reinterpret_cast<void*>(static_cast<std::uintptr_t>(a.y));
    p.bias = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.bias));
    p.scale = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(a.scale));
    p.n = a.n; p.cin = a.cin; p.h = a.h; p.wd = a.wd; p.cout = a.cout; p.kh = a.kh; p.kw = a.kw;
    p.sh = a.sh; p.sw = a.sw; p.ph = a.ph; p.pw = a.pw; p.dh = a.dh; p.dw = a.dw; p.groups = a.groups;
    p.act = a.act;
    p.accum = a.accum;
    return p;
}

}  // namespace

bool conv_entry(const gpu::Conv2d& p) {
    DeviceCtx& d = device(p.dev.index);
    if (coopmat_ok(d, p)) {
        if (!fits_grid(p, 64, 64)) gpu::fail(p.op, "image too large for one dispatch");
        conv_coopmat(d, p);
        return true;
    }
    if (p.scale) return false;
    if (implicit_gemm_ok(p)) {
        if (!fits_grid(p, 64, 64)) gpu::fail(p.op, "image too large for one dispatch");
        conv_simt(d, p);
        return true;
    }
    return false;
}

void set_conv_override(int mode) { gpu::set_conv_override(mode); }

const char* conv2d_path(DeviceCtx& d, const Conv2dArgs& a) {
    const gpu::Conv2d p = problem(d, a);
    if (coopmat_ok(d, p)) return "coopmat";
    if (implicit_gemm_ok(p)) return "simt";
    return "direct";
}

void conv2d(DeviceCtx& d, const Conv2dArgs& a) {
    if (a.n == 0) return;
    gpu::Conv2d p = problem(d, a);
    if (a.scale != 0 && !(a.dt == Dtype::FP16 && coopmat_ok(d, p))) {
        // INT8 weights outside the cooperative-matrix kernel: an FP16 copy of
        // the (small) weight.
        const int K = a.cin / a.groups * a.kh * a.kw;
        QuantW q;
        q.fmt = QF_INT8; q.w = a.w; q.scale = a.scale; q.rows = a.cout; q.k = K;
        q.rowbytes = static_cast<std::uint32_t>(K);
        Tensor w16 = Tensor::empty_on(Device::vulkan(d.index()), a.cout, K, Dtype::FP16);
        dequant(d, q, addr(w16.data));
        p.w = w16.data;
        p.scale = nullptr;
        gpu::conv2d(p);
        return;
    }
    gpu::conv2d(p);
}

}  // namespace brotensor::detail::vulkan
