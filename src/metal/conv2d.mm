// Metal's gpu::conv2d entry: a pointwise convolution as one batched GEMM,
// the FP16 simdgroup-matrix implicit GEMM (MirKind::ConvCm, also FP16
// activations over INT8 weights), the tiled SIMT implicit GEMM (ConvSimt,
// 64x64 or 128x128); everything else falls to the shared direct kernel. The
// convolution ops are src/gpu/ops_conv.cpp.

#include "mtl_mir_cache.h"

#include "../gpu/conv.h"
#include "../gpu/launch.h"
#include "../vulkan/shaders/op_codes.h"

#include <algorithm>
#include <cstdint>

#import "internal.h"

namespace brotensor::detail::metal {

namespace {

std::uint64_t cdiv_u64(std::uint64_t a, std::uint64_t b) { return (a + b - 1u) / b; }

bool small_geometry(const gpu::Conv2d& p) {
    return p.kh <= 255 && p.kw <= 255 && p.sh <= 255 && p.sw <= 255 && p.ph <= 255 && p.pw <= 255 &&
           p.dh <= 255 && p.dw <= 255;
}

std::uint64_t geometry_key(const gpu::Conv2d& p) {
    return (static_cast<std::uint64_t>(p.kh & 0xff) << 0) | (static_cast<std::uint64_t>(p.kw & 0xff) << 8) |
           (static_cast<std::uint64_t>(p.sh & 0xff) << 16) | (static_cast<std::uint64_t>(p.sw & 0xff) << 24) |
           (static_cast<std::uint64_t>(p.ph & 0xff) << 32) | (static_cast<std::uint64_t>(p.pw & 0xff) << 40) |
           (static_cast<std::uint64_t>(p.dh & 0xff) << 48) | (static_cast<std::uint64_t>(p.dw & 0xff) << 56);
}

bool cm_eligible(const gpu::Conv2d& p) {
    const int P = p.ho * p.wo;
    const int M = p.cout / p.groups;
    const int K = (p.cin / p.groups) * p.kh * p.kw;
    if (M < 16 || K < 16 || static_cast<std::size_t>(M) * static_cast<std::size_t>(P) < 1024u) return false;
    if (!small_geometry(p) || P % 8 != 0) return false;
    return cdiv_u64(P, 64u) <= 65535u && cdiv_u64(M, 64u) <= 65535u;
}

void run_conv_cm(const gpu::Conv2d& p) {
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(p.cout / p.groups);
    const std::uint32_t K = static_cast<std::uint32_t>((p.cin / p.groups) * p.kh * p.kw);
    // 128x64 (cfg_idx=2, ~30 KiB shared) when M fills 128 rows cleanly, else
    // 64x64 (cfg_idx=3, ~20 KiB shared); both within Metal's 32 KiB.
    const double fill128 = double(M) / double(cdiv_u64(M, 128u) * 128u);
    const std::uint32_t cfg_idx = (M >= 128u && fill128 >= 0.9 &&
                                   cdiv_u64(M, 128u) * cdiv_u64(P, 64u) * std::uint64_t(p.n) * p.groups >= 24u)
                                  ? 2u : 3u;
    const MetalCmTile tile = metal_cm_tile(cfg_idx);
    const auto x_addr = reinterpret_cast<std::uintptr_t>(p.x);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(p.w);
    const auto y_addr = reinterpret_cast<std::uintptr_t>(p.y);
    const auto b_addr = reinterpret_cast<std::uintptr_t>(p.bias);
    const std::uint32_t qa = p.scale ? static_cast<std::uint32_t>(QF_INT8) : 0u;
    const bool avec = qa != 0u ? (w_addr % 8u == 0u && K % 8u == 0u) : (w_addr % 16u == 0u && K % 8u == 0u);
    const bool rowch = p.wo % 8 == 0;
    std::uint32_t bvec = 0u;
    if (p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 && (p.h * p.wd) % 8 == 0 &&
        x_addr % 16u == 0u) {
        bvec = 1u;
    } else if (p.sw == 1 && rowch && p.wd % 8 == 0 && x_addr % 16u == 0u) {
        bvec = 2u;
    }
    const std::uint32_t op = (cfg_idx & 3u) | ((bvec & 3u) << 8) | ((qa & 0x0fu) << 12);
    const std::uint8_t base_flags = static_cast<std::uint8_t>(
        (avec ? 1u : 0u) | (p.bias ? 4u : 0u) | (rowch ? 8u : 0u) | (p.accum ? 16u : 0u));
    auto kernel = [&](bool direct) -> MirKernel {
        const std::uint8_t flags = static_cast<std::uint8_t>(base_flags | (direct ? 2u : 0u));
        return mir_kernel({MirKind::ConvCm, op, Dtype::FP16, Dtype::FP32, 1, Dtype::FP32, flags, geometry_key(p)});
    };
    const bool direct_ok = P % 8u == 0u && y_addr % 16u == 0u && (!p.bias || b_addr % 16u == 0u);
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv_u64(P, tile.bn));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv_u64(M, tile.bm));
    const std::uint32_t fx = direct_ok ? P / tile.bn : 0u;
    const std::uint32_t fy = direct_ok ? M / tile.bm : 0u;
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        const void* ptrs[] = {
            static_cast<const char*>(p.x) + std::size_t(i0) * p.cin * p.h * p.wd * 2u,
            p.w,
            static_cast<const char*>(p.y) + std::size_t(i0) * p.cout * P * 2u,
            p.bias,
            p.scale,
        };
        const std::uint32_t gz = static_cast<std::uint32_t>(ni * p.groups);
        auto run = [&](const MirKernel& mk, std::uint32_t tm0, std::uint32_t tn0, std::uint32_t dx,
                       std::uint32_t dy) {
            const std::int32_t ints[] = {
                static_cast<std::int32_t>(M), static_cast<std::int32_t>(P), static_cast<std::int32_t>(K),
                p.h, p.wd, p.wo, p.cin, p.cout, p.groups,
                static_cast<std::int32_t>(tm0), static_cast<std::int32_t>(tn0),
            };
            mir_dispatch_args_3d(mk, dx, dy, gz, p.op, ptrs, ints, {});
        };
        if (fx > 0u && fy > 0u) {
            run(kernel(true), 0u, 0u, fx, fy);
            if (fx < gx) run(kernel(false), 0u, fx, gx - fx, gy);
            if (fy < gy) run(kernel(false), fy, 0u, fx, gy - fy);
        } else {
            run(kernel(false), 0u, 0u, gx, gy);
        }
    }
}

bool simt_eligible(const gpu::Conv2d& p) {
    const int cgo = p.cout / p.groups;
    const int k = (p.cin / p.groups) * p.kh * p.kw;
    if (cgo < 16 || k < 16 || !small_geometry(p)) return false;
    const std::uint64_t P = static_cast<std::uint64_t>(p.ho) * static_cast<std::uint64_t>(p.wo);
    return (P + 63u) / 64u <= 65535u && (static_cast<std::uint64_t>(cgo) + 63u) / 64u <= 65535u;
}

void run_conv_simt(const gpu::Conv2d& p) {
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(p.cout / p.groups);
    const std::uint32_t K = static_cast<std::uint32_t>((p.cin / p.groups) * p.kh * p.kw);
    const std::uint64_t tiles_big = cdiv_u64(M, 128u) * cdiv_u64(P, 128u) * std::uint64_t(p.n) * p.groups;
    const bool big128 = tiles_big >= 160u;
    const std::uint32_t bm = big128 ? 128u : 64u;
    const std::uint32_t bn = big128 ? 128u : 64u;
    const std::uint8_t flags = static_cast<std::uint8_t>((big128 ? 1u : 0u) | (p.accum ? 2u : 0u) |
                                                         (p.bias ? 4u : 0u));
    const MirKernel mk = mir_kernel({MirKind::ConvSimt, static_cast<std::uint32_t>(p.act) & 0x0fu, p.dt,
                                     Dtype::FP32, 1, Dtype::FP32, flags, geometry_key(p)});
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv_u64(P, bn));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv_u64(M, bm));
    const std::size_t es = dtype_size_bytes(p.dt);
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        const void* ptrs[] = {
            static_cast<const char*>(p.x) + std::size_t(i0) * p.cin * p.h * p.wd * es,
            p.w,
            static_cast<const char*>(p.y) + std::size_t(i0) * p.cout * P * es,
            p.bias,
        };
        const std::int32_t ints[] = {
            static_cast<std::int32_t>(M), static_cast<std::int32_t>(P), static_cast<std::int32_t>(K),
            p.h, p.wd, p.wo, p.cin, p.cout, p.groups,
        };
        mir_dispatch_args_3d(mk, gx, gy, static_cast<std::uint32_t>(ni * p.groups), p.op, ptrs, ints, {});
    }
}

}  // namespace

bool conv_entry(const gpu::Conv2d& p) {
    const int mode = gpu::conv_override();
    if (!p.bias && !p.scale && !p.accum && p.act == 0 && p.groups == 1 && p.kh == 1 && p.kw == 1 && p.sh == 1 &&
        p.sw == 1 && p.ph == 0 && p.pw == 0) {
        const int HW = p.h * p.wd;
        gpu::Gemm g;
        g.op = p.op;
        g.dev = p.dev;
        g.a = p.w; g.lda = p.cin;
        g.b = p.x; g.nb = true; g.ldb = HW;
        g.c = p.y; g.ldc = HW;
        g.da = g.db = g.dc = p.dt;
        g.m = p.cout; g.n = HW; g.k = p.cin;
        g.batch = p.n;
        g.sb = static_cast<long long>(p.cin) * HW;
        g.sc = static_cast<long long>(p.cout) * HW;
        gpu::gemm(g);
        return true;
    }
    if (p.dt == Dtype::FP16 && p.act == 0 && mode == 0 && cm_eligible(p)) {
        run_conv_cm(p);
        return true;
    }
    if (p.scale) return false;
    if (simt_eligible(p)) {
        run_conv_simt(p);
        return true;
    }
    return false;
}

bool try_conv2d_int8w_cm(const Tensor& X, const Tensor& W_int8, const Tensor& scales, const Tensor* bias, int N,
                         int C_in, int H, int W, int C_out, int H_out, int W_out, int kH, int kW, int stride_h,
                         int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups, Tensor& Y) {
    gpu::Conv2d p;
    p.op = "conv2d_int8w_fp16_forward";
    p.dev = X.device;
    p.dt = X.dtype;
    p.x = X.data; p.w = W_int8.data; p.y = Y.data;
    p.bias = (bias && bias->size() > 0) ? bias->data : nullptr;
    p.scale = scales.data;
    p.n = N; p.cin = C_in; p.h = H; p.wd = W; p.cout = C_out; p.ho = H_out; p.wo = W_out;
    p.kh = kH; p.kw = kW; p.sh = stride_h; p.sw = stride_w; p.ph = pad_h; p.pw = pad_w; p.dh = dil_h; p.dw = dil_w;
    p.groups = groups;
    if (X.dtype != Dtype::FP16 || !cm_eligible(p)) return false;
    run_conv_cm(p);
    return true;
}

}  // namespace brotensor::detail::metal
