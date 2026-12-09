// The implicit-GEMM convolutions, written once over gpu::launch: the
// cooperative-matrix kernel (MirKind::ConvCm, SPIR-V cooperative matrix, MSL
// simdgroup matrix, PTX wmma) for 16-bit operands and FP16 over INT8 weights,
// and the SIMT kernel (ConvSimt) for any dtype. The output-channel axis is M,
// the output pixels N and the gathered C_in kh kw window K; each image and
// group is one z slice. A backend's conv entry decides which its device runs.

#include "conv.h"
#include "launch.h"

#include "../kernels/mir_gemm_cm.h"
#include "../kernels/op_codes.h"

#include <algorithm>
#include <cstdint>

namespace brotensor::gpu {

namespace {

using kernels::MirKey;
using kernels::MirKind;

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1u) / b; }

int cgo(const Conv2d& p) { return p.cout / p.groups; }
int kdim(const Conv2d& p) { return p.cin / p.groups * p.kh * p.kw; }

// The kernels bake the window geometry into the key a byte each.
bool small_geometry(const Conv2d& p) {
    return p.kh <= 255 && p.kw <= 255 && p.sh <= 255 && p.sw <= 255 && p.ph <= 255 && p.pw <= 255 &&
           p.dh <= 255 && p.dw <= 255;
}

std::uint64_t geometry_key(const Conv2d& p) {
    return (static_cast<std::uint64_t>(p.kh & 0xff) << 0) | (static_cast<std::uint64_t>(p.kw & 0xff) << 8) |
           (static_cast<std::uint64_t>(p.sh & 0xff) << 16) | (static_cast<std::uint64_t>(p.sw & 0xff) << 24) |
           (static_cast<std::uint64_t>(p.ph & 0xff) << 32) | (static_cast<std::uint64_t>(p.pw & 0xff) << 40) |
           (static_cast<std::uint64_t>(p.dh & 0xff) << 48) | (static_cast<std::uint64_t>(p.dw & 0xff) << 56);
}

// Both kernels tile M and N by at least 64; one dispatch is 65535 groups a side.
bool igemm_ok(const Conv2d& p) {
    return cgo(p) >= 16 && kdim(p) >= 16 && small_geometry(p) &&
           cdiv(std::uint64_t(p.ho) * p.wo, 64u) <= 65535u && cdiv(cgo(p), 64u) <= 65535u;
}

// Tile choice on (M = Cg_out, N = H_out W_out, Z = images * groups): the
// implicit GEMM is bound by gathering B, so the winners are the tiles with
// the fewest B chunks per thread: 256x128 when M fills 256-row tiles, there
// are >= 48 of them and the device's shared memory holds it; 128x64 when M
// fills 128-row tiles and there are enough to give every resident workgroup
// slot one (24 where the device does not say); else 64x64. A tile row more
// than 10% empty loses more than the bigger tile gains.
std::uint32_t pick_cm(Device dev, std::uint64_t m, std::uint64_t n, std::uint64_t z) {
    const Caps c = caps(dev);
    const std::uint64_t enough = std::max<std::uint64_t>(24u, c.resident_groups);
    auto fill = [&](std::uint64_t bm) { return double(m) / double(cdiv(m, bm) * bm); };
    auto fits = [&](std::uint32_t idx) { return kernels::conv_cm_shared_bytes(idx) <= c.shared_bytes; };
    if (fits(0) && m >= 256 && fill(256) >= 0.9 && cdiv(m, 256) * cdiv(n, 128) * z >= std::max<std::uint64_t>(48u, enough)) {
        return 0u;
    }
    if (fits(2) && m >= 128 && fill(128) >= 0.9 && cdiv(m, 128) * cdiv(n, 64) * z >= enough) return 2u;
    return 3u;
}

}  // namespace

bool conv2d_cm(const Conv2d& p) {
    if (conv_override() != 0 || p.dt == Dtype::FP32 || !igemm_ok(p)) return false;
    std::uint32_t pin = 0;
    if (subgroup_lanes(p.dev, 32, pin) != 32) return false;
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(cgo(p));
    const std::uint32_t K = static_cast<std::uint32_t>(kdim(p));
    const std::uint32_t idx = pick_cm(p.dev, M, P, std::uint64_t(p.n) * p.groups);
    const kernels::GemmCmTile& t = kernels::kGemmCmTiles[idx];
    const std::uint64_t x = addr(p.x), w = addr(p.w), y = addr(p.y), bias = addr(p.bias);
    const bool avec = p.scale ? w % 8 == 0 && K % 8 == 0 : w % 16 == 0 && K % 8 == 0;
    const bool rowch = p.wo % 8 == 0;
    std::uint32_t bvec = 0;
    if (p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 && (p.h * p.wd) % 8 == 0 &&
        x % 16 == 0) {
        bvec = 1;  // a pointwise B row is 16-byte chunks of X
    } else if (p.sw == 1 && rowch && p.wd % 8 == 0 && x % 16 == 0) {
        bvec = 2;  // stride-1 rows: two aligned chunks shifted into place
    }
    // The direct fragment store is FP16 only; BF16 goes through the scratch epilogue.
    const bool direct_ok = p.dt == Dtype::FP16 && P % 8 == 0 && y % 16 == 0 &&
                           (bias == 0 || (bias % 16 == 0 && (p.groups == 1 || M % 8 == 0)));
    const std::uint32_t qa = p.scale ? static_cast<std::uint32_t>(QF_INT8) : 0u;
    const std::uint32_t op = idx | ((static_cast<std::uint32_t>(p.act) & 0x0fu) << 4) | ((bvec & 3u) << 8) |
                             ((qa & 0x0fu) << 12);
    const std::uint8_t base_flags = static_cast<std::uint8_t>((avec ? 1u : 0u) | (bias ? 4u : 0u) |
                                                              (rowch ? 8u : 0u) | (p.accum ? 16u : 0u));
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv(P, t.bn));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv(M, t.bm));
    // Full tiles run the unguarded kernel that stores fragments directly; the
    // ragged right and bottom strips run the guarded one.
    const std::uint32_t fx = direct_ok ? P / t.bn : 0, fy = direct_ok ? M / t.bm : 0;
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        const char* xi = static_cast<const char*>(p.x) + std::size_t(i0) * p.cin * p.h * p.wd * 2u;
        char* yi = static_cast<char*>(p.y) + std::size_t(i0) * p.cout * P * 2u;
        auto run = [&](bool direct, std::uint32_t tm0, std::uint32_t tn0, std::uint32_t dx, std::uint32_t dy) {
            Launch l;
            l.op = p.op;
            l.dev = p.dev;
            l.key = MirKey{MirKind::ConvCm, op, p.dt, Dtype::FP32, 1, Dtype::FP32,
                           static_cast<std::uint8_t>(base_flags | (direct ? 2u : 0u)), geometry_key(p)};
            l.grid = {dx, dy, static_cast<std::uint32_t>(ni * p.groups)};
            l.subgroup = pin;
            l.flops = 2.0 * double(M) * P * K * ni * p.groups;
            launch(l, {xi, p.w, yi, p.bias, p.scale, static_cast<std::int32_t>(M), static_cast<std::int32_t>(P),
                       static_cast<std::int32_t>(K), p.h, p.wd, p.wo, p.cin, p.cout, p.groups, tm0, tn0});
        };
        if (fx > 0 && fy > 0) {
            run(true, 0u, 0u, fx, fy);
            if (fx < gx) run(false, 0u, fx, gx - fx, gy);
            if (fy < gy) run(false, fy, 0u, fx, gy - fy);
        } else {
            run(false, 0u, 0u, gx, gy);
        }
    }
    return true;
}

bool conv2d_simt(const Conv2d& p) {
    if (conv_override() == 2 || p.scale || !igemm_ok(p)) return false;
    const std::uint32_t P = static_cast<std::uint32_t>(p.ho * p.wo);
    const std::uint32_t M = static_cast<std::uint32_t>(cgo(p));
    const std::uint32_t K = static_cast<std::uint32_t>(kdim(p));
    // 128x128 tiles (8x8 per thread) once there are enough of them, else 64x64.
    const bool big = cdiv(M, 128u) * cdiv(P, 128u) * std::uint64_t(p.n) * p.groups >= 160;
    const std::uint32_t tile = big ? 128u : 64u;
    const std::uint8_t flags =
        static_cast<std::uint8_t>((big ? 1u : 0u) | (p.accum ? 2u : 0u) | (p.bias ? 4u : 0u));
    Launch l;
    l.op = p.op;
    l.dev = p.dev;
    l.key = MirKey{MirKind::ConvSimt, static_cast<std::uint32_t>(p.act) & 0x0fu, p.dt, Dtype::FP32, 1, Dtype::FP32,
                   flags, geometry_key(p)};
    const std::size_t es = dtype_size_bytes(p.dt);
    const int per = std::max(1, 65535 / p.groups);
    for (int i0 = 0; i0 < p.n; i0 += per) {
        const int ni = std::min(per, p.n - i0);
        l.grid = {static_cast<std::uint32_t>(cdiv(P, tile)), static_cast<std::uint32_t>(cdiv(M, tile)),
                  static_cast<std::uint32_t>(ni * p.groups)};
        l.flops = 2.0 * double(M) * P * K * ni * p.groups;
        launch(l, {static_cast<const char*>(p.x) + std::size_t(i0) * p.cin * p.h * p.wd * es, p.w,
                   static_cast<char*>(p.y) + std::size_t(i0) * p.cout * P * es, p.bias, static_cast<std::int32_t>(M),
                   static_cast<std::int32_t>(P), static_cast<std::int32_t>(K), p.h, p.wd, p.wo, p.cin, p.cout,
                   p.groups});
    }
    return true;
}

}  // namespace brotensor::gpu
