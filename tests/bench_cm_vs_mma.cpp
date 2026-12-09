// Hand-run microbench (not a ctest): on CUDA, the FP16 NT GEMM through
// gpu::gemm (CUDA's own tensor-core kernels) against the single-source
// cooperative-matrix GEMM (MirKind::GemmCm, the Vulkan / Metal kernel)
// lowered to PTX wmma and launched through gpu::launch in each of its tile
// configurations. Reports ms and GFLOP/s = 2 M N K / time per variant.

#include "../src/gpu/attention.h"
#include "../src/gpu/conv.h"
#include "../src/gpu/launch.h"
#include "../src/kernels/mir_fa_bwd_cm.h"
#include "../src/kernels/mir_key.h"
#include "../src/kernels/op_codes.h"

#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include "bench_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <random>
#include <vector>

using brotensor::Device;
using brotensor::Dtype;
using brotensor::Tensor;
namespace gpu = brotensor::gpu;
namespace kernels = brotensor::kernels;

namespace {

Device g_dev = Device::CPU;

Tensor rand16(int r, int c, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(r) * c);
    for (auto& x : h) x = brotensor::fp32_to_fp16_bits(dist(rng));
    return Tensor::from_host_fp16_on(g_dev, h.data(), r, c);
}

// The GemmCm tile configurations (src/vulkan/gemm.cpp kCmCfgs): bm, bn.
constexpr std::uint32_t kCfg[4][2] = {{256, 128}, {128, 128}, {128, 64}, {64, 64}};

// Largest |a - b| over the output, relative to the largest |a|.
double rel_diff(const std::vector<std::uint16_t>& a, const Tensor& t) {
    const std::vector<std::uint16_t> b = t.to_host_vector_fp16();
    double num = 0, den = 1e-30;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = brotensor::fp16_bits_to_fp32(a[i]), y = brotensor::fp16_bits_to_fp32(b[i]);
        num = std::max(num, std::abs(x - y));
        den = std::max(den, std::abs(x));
    }
    return num / den;
}

double run_ms(int reps, const std::function<void()>& body) {
    auto run = [&] {
        for (int r = 0; r < reps; ++r) body();
    };
    return bt_bench::time_min_ms(run) / reps;
}

void bench_shape(int M, int N, int K) {
    const double flop = 2.0 * M * N * K;
    const int reps = flop > 5e10 ? 2 : flop > 5e9 ? 8 : 40;
    Tensor A = rand16(M, K, 1), B = rand16(N, K, 2);
    Tensor C = Tensor::zeros_on(g_dev, M, N, Dtype::FP16);
    auto line = [&](const char* tag, double ms, double diff = -1) {
        std::printf("  M=%-5d N=%-5d K=%-5d %-12s %8.3f ms %9.1f GFLOP/s", M, N, K, tag, ms, flop / (ms * 1e6));
        if (diff >= 0) std::printf("  rel diff %.2e", diff);
        std::printf("\n");
    };

    gpu::Gemm g;
    g.op = "bench";
    g.dev = g_dev;
    g.a = A.data; g.b = B.data; g.c = C.data;
    g.da = g.db = g.dc = Dtype::FP16;
    g.m = M; g.n = N; g.k = K;
    g.lda = K; g.ldb = K; g.ldc = N;
    line("cuda mma", run_ms(reps, [&] { gpu::gemm(g); }));
    const std::vector<std::uint16_t> ref = C.to_host_vector_fp16();

    for (std::uint32_t idx = 0; idx < 4; ++idx) {
        Tensor Cc = Tensor::zeros_on(g_dev, M, N, Dtype::FP16);
        const std::uint32_t bm = kCfg[idx][0], bn = kCfg[idx][1];
        const bool direct = M % bm == 0 && N % bn == 0;
        gpu::Launch l;
        l.op = "bench_cm";
        l.dev = g_dev;
        // op: tile config, EPI_STORE, no activation, no quantised B; flags:
        // vectorised loads (4), unguarded full tiles (8).
        l.key = kernels::MirKey{kernels::MirKind::GemmCm, idx, Dtype::FP16, Dtype::FP16, 1, Dtype::FP16,
                                static_cast<std::uint8_t>(4u | (direct ? 8u : 0u))};
        l.grid.x = (N + bn - 1) / bn;
        l.grid.y = (M + bm - 1) / bm;
        char tag[16];
        std::snprintf(tag, sizeof tag, "cm %ux%u", bm, bn);
        try {
            const double ms = run_ms(reps, [&] {
                gpu::launch(l, {A.data, B.data, Cc.data, nullptr, nullptr, nullptr, M, N, K, K, K, N, 0, 0, 0, N / 2,
                                0, 0});
            });
            line(tag, ms, rel_diff(ref, Cc));
        } catch (const std::exception& e) {
            std::printf("  M=%-5d N=%-5d K=%-5d %-12s failed: %s\n", M, N, K, tag, e.what());
        }
    }
}

// A 3x3, stride-1, pad-1 FP16 convolution (N, C -> Co, H x W): gpu::conv2d
// (CUDA's implicit-GEMM tensor-core kernel) against MirKind::ConvCm in the
// 128x64 and 64x64 tiles (src/vulkan/ops_conv.cpp's launch).
void bench_conv(int N, int C, int Co, int H, int W) {
    const double flop = 2.0 * N * Co * H * W * C * 9.0;
    const int reps = flop > 5e10 ? 2 : flop > 5e9 ? 8 : 40;
    Tensor X = rand16(N, C * H * W, 3), Wt = rand16(Co, C * 9, 4);
    Tensor Y = Tensor::zeros_on(g_dev, N, Co * H * W, Dtype::FP16);
    auto line = [&](const char* tag, double ms, double diff = -1) {
        std::printf("  conv N=%d %4d->%-4d %3dx%-3d %-12s %8.3f ms %9.1f GFLOP/s", N, C, Co, H, W, tag, ms,
                    flop / (ms * 1e6));
        if (diff >= 0) std::printf("  rel diff %.2e", diff);
        std::printf("\n");
    };
    gpu::Conv2d p;
    p.op = "bench_conv";
    p.dev = g_dev;
    p.dt = Dtype::FP16;
    p.x = X.data; p.w = Wt.data; p.y = Y.data;
    p.n = N; p.cin = C; p.h = H; p.wd = W; p.cout = Co; p.kh = p.kw = 3; p.ph = p.pw = 1;
    line("cuda mma", run_ms(reps, [&] { gpu::conv2d(p); }));
    const std::vector<std::uint16_t> ref = Y.to_host_vector_fp16();

    const std::uint32_t M = static_cast<std::uint32_t>(Co), P = static_cast<std::uint32_t>(H * W),
                        K = static_cast<std::uint32_t>(C * 9);
    // kh, kw, sh, sw, ph, pw, dh, dw a byte each.
    const std::uint64_t geom = 3ull | (3ull << 8) | (1ull << 16) | (1ull << 24) | (1ull << 32) | (1ull << 40) |
                               (1ull << 48) | (1ull << 56);
    const std::uint32_t tiles[2][3] = {{2u, 128, 64}, {3u, 64, 64}};
    for (const auto& t : tiles) {
        const std::uint32_t idx = t[0], bm = t[1], bn = t[2];
        const bool direct = P % bn == 0 && M % bm == 0;
        gpu::Launch l;
        l.op = "bench_conv_cm";
        l.dev = g_dev;
        // op: tile, no activation, row-chunked B gather (2 << 8); flags:
        // vector A (1), unguarded tiles (2), row chunks (8).
        l.key = kernels::MirKey{kernels::MirKind::ConvCm, idx | (2u << 8), Dtype::FP16, Dtype::FP32, 1,
                                Dtype::FP32, static_cast<std::uint8_t>(1u | (direct ? 2u : 0u) | 8u), geom};
        l.grid.x = (P + bn - 1) / bn;
        l.grid.y = (M + bm - 1) / bm;
        l.grid.z = static_cast<std::uint32_t>(N);
        char tag[16];
        std::snprintf(tag, sizeof tag, "cm %ux%u", bm, bn);
        Tensor Yc = Tensor::zeros_on(g_dev, N, Co * H * W, Dtype::FP16);
        try {
            const double ms = run_ms(reps, [&] {
                gpu::launch(l, {X.data, Wt.data, Yc.data, nullptr, nullptr, static_cast<std::int32_t>(M),
                                static_cast<std::int32_t>(P), static_cast<std::int32_t>(K), H, W, W, C, Co, 1, 0, 0});
            });
            line(tag, ms, rel_diff(ref, Yc));
        } catch (const std::exception& e) {
            std::printf("  conv %-12s failed: %s\n", tag, e.what());
        }
    }
}

// Causal FP16 prefill attention, L queries over L keys, H heads of width hd,
// packed (L, H hd) rows: gpu::flash (CUDA's fused tensor-core kernel) against
// MirKind::FaCm (src/vulkan/ops_attention.cpp's launch, unsplit) for each
// key-block bc and subgroup count nsg.
void bench_flash(int L, int H, int hd) {
    const double flop = 4.0 * H * double(L) * L * hd / 2.0;  // causal: half the score matrix
    const int reps = flop > 5e10 ? 2 : flop > 5e9 ? 8 : 40;
    const int ld = H * hd;
    Tensor Q = rand16(L, ld, 5), K = rand16(L, ld, 6), V = rand16(L, ld, 7);
    Tensor O = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16);
    auto line = [&](const char* tag, double ms, double diff = -1) {
        std::printf("  flash L=%-5d H=%-3d hd=%-4d %-12s %8.3f ms %9.1f GFLOP/s", L, H, hd, tag, ms,
                    flop / (ms * 1e6));
        if (diff >= 0) std::printf("  rel diff %.2e", diff);
        std::printf("\n");
    };
    gpu::AttnProblem p;
    p.dev = g_dev;
    p.dt = Dtype::FP16;
    p.q = gpu::addr(Q.data); p.k = gpu::addr(K.data); p.v = gpu::addr(V.data); p.o = gpu::addr(O.data);
    p.lq = p.lk = L;
    p.ldq = p.ldk = p.ldo = ld;
    p.hd = hd; p.hq = p.hkv = H;
    p.causal = true;
    line("cuda mma", run_ms(reps, [&] { gpu::flash(p); }));
    const std::vector<std::uint16_t> ref = O.to_host_vector_fp16();

    const std::uint32_t cfgs[][2] = {{64, 4}, {32, 4}, {64, 2}, {32, 2}};
    for (const auto& c : cfgs) {
        const std::uint32_t bc = c[0], nsg = c[1], br = nsg * 16;
        Tensor Oc = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16);
        const std::uint32_t nqb = (static_cast<std::uint32_t>(L) + br - 1) / br;
        const std::uint32_t full = static_cast<std::uint32_t>(L) / br;
        const std::uint32_t op = static_cast<std::uint32_t>(hd) | (bc << 16) | (FA_MODE_ROWS << 24);
        auto key = [&](bool direct) {
            // flags: vectorised loads (2), direct fragment store (4).
            return kernels::MirKey{kernels::MirKind::FaCm, op, Dtype::FP16, Dtype::FP32,
                                   static_cast<std::uint8_t>(nsg), Dtype::FP32,
                                   static_cast<std::uint8_t>(2u | (direct ? 4u : 0u))};
        };
        const float scale = static_cast<float>(1.4426950408889634 / std::sqrt(double(hd)));
        auto run = [&](bool direct, std::uint32_t b0, std::uint32_t n) {
            gpu::Launch l;
            l.op = "bench_fa_cm";
            l.dev = g_dev;
            l.key = key(direct);
            l.grid = {n, static_cast<std::uint32_t>(H), 1};
            gpu::launch(l, {Q.data, K.data, V.data, Oc.data, nullptr, nullptr, nullptr, nullptr, L, L, ld, ld, ld, 1,
                            0, 1, 0, L, H, static_cast<std::int32_t>(b0), 0, scale, 0.0f});
        };
        char tag[16];
        std::snprintf(tag, sizeof tag, "cm bc%u x%u", bc, nsg);
        try {
            const double ms = run_ms(reps, [&] {
                if (full > 0) run(true, 0, full);
                if (full < nqb) run(false, full, nqb - full);
            });
            line(tag, ms, rel_diff(ref, Oc));
        } catch (const std::exception& e) {
            std::printf("  flash %-12s failed: %s\n", tag, e.what());
        }
    }
}

// The causal FP16 attention backward at the same shapes: gpu::flash_backward
// (CUDA's tensor-core kernels) against MirKind::FaBwdCm's three passes
// (statistics, dQ, dK / dV; src/vulkan/ops_fa_bwd.cpp's launch and tiles,
// narrowed to fit shared memory). Compares dQ.
void bench_flash_bwd(int L, int H, int hd) {
    const double flop = 10.0 * H * double(L) * L * hd / 2.0;  // 5 GEMMs over half the score matrix
    const int reps = flop > 5e10 ? 2 : flop > 5e9 ? 8 : 40;
    const int ld = H * hd;
    Tensor Q = rand16(L, ld, 8), K = rand16(L, ld, 9), V = rand16(L, ld, 10), G = rand16(L, ld, 11);
    Tensor dQ = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16), dK = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16),
           dV = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16);
    auto line = [&](const char* tag, double ms, double diff = -1) {
        std::printf("  bwd   L=%-5d H=%-3d hd=%-4d %-12s %8.3f ms %9.1f GFLOP/s", L, H, hd, tag, ms,
                    flop / (ms * 1e6));
        if (diff >= 0) std::printf("  rel diff dQ %.2e", diff);
        std::printf("\n");
    };
    gpu::FlashBwd p;
    p.dev = g_dev;
    p.dt = Dtype::FP16;
    p.q = gpu::addr(Q.data); p.k = gpu::addr(K.data); p.v = gpu::addr(V.data); p.g = gpu::addr(G.data);
    p.dq = gpu::addr(dQ.data); p.dk = gpu::addr(dK.data); p.dv = gpu::addr(dV.data);
    p.lq = p.lk = L;
    p.ldq = p.ldk = p.ldg = p.ldq_out = p.ldk_out = ld;
    p.hd = hd; p.heads = H;
    p.causal = true;
    line("cuda mma", run_ms(reps, [&] { gpu::flash_backward(p); }));
    const std::vector<std::uint16_t> ref = dQ.to_host_vector_fp16();

    // Per pass (statistics, dQ, dK / dV): subgroups, streamed rows, A in registers.
    std::uint32_t nsg[3] = {4, 4, 4}, bn[3] = {32, 16, 16}, areg[3] = {1, 0, 0};
    if (hd <= 64) {
        const std::uint32_t n2[3] = {2, 2, 4}, b2[3] = {16, 16, 16}, a2[3] = {1, 1, 1};
        std::copy(n2, n2 + 3, nsg); std::copy(b2, b2 + 3, bn); std::copy(a2, a2 + 3, areg);
    }
    const std::uint32_t pass_of[3] = {0u, 2u, 1u};
    const std::uint32_t shared = gpu::caps(g_dev).shared_bytes;
    for (int i = 0; i < 3; ++i) {
        auto bytes = [&] {
            kernels::FaBwdCmSpec s;
            s.dt = Dtype::FP16; s.hd = static_cast<std::uint32_t>(hd); s.nsg = nsg[i]; s.bn = bn[i];
            s.pass = pass_of[i]; s.areg = areg[i] != 0;
            return kernels::fa_bwd_cm_shared_bytes(s);
        };
        if (bytes() > shared) bn[i] = 16;
        if (bytes() > shared) nsg[i] = 2;
    }
    Tensor stats = Tensor::empty_on(g_dev, H * L * 4, 1, Dtype::FP32);
    Tensor dQc = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16), dKc = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16),
           dVc = Tensor::zeros_on(g_dev, L, ld, Dtype::FP16);
    const float s2 = static_cast<float>(1.4426950408889634 / std::sqrt(double(hd)));
    const float s1 = static_cast<float>(1.0 / std::sqrt(double(hd)));
    auto run = [&] {
        for (int i = 0; i < 3; ++i) {
            const std::uint32_t pass = pass_of[i], bo = 16 * nsg[i];
            gpu::Launch l;
            l.op = "bench_fa_bwd_cm";
            l.dev = g_dev;
            const std::uint32_t op = static_cast<std::uint32_t>(hd) | (bn[i] << 16) | (FA_MODE_ROWS << 24) | (pass << 28);
            l.key = kernels::MirKey{kernels::MirKind::FaBwdCm, op, Dtype::FP16, Dtype::FP32,
                                    static_cast<std::uint8_t>(nsg[i]), Dtype::FP32,
                                    static_cast<std::uint8_t>(2u | (areg[i] ? 4u : 0u))};
            l.grid = {(static_cast<std::uint32_t>(L) + bo - 1) / bo, static_cast<std::uint32_t>(H), 1};
            gpu::launch(l, {Q.data, K.data, V.data, G.data, nullptr, nullptr, nullptr, stats.data,
                            pass == 2 ? dQc.data : dKc.data, dVc.data, L, L, ld, ld, ld, ld, 0, 1, 0, s2, s1});
        }
    };
    char tag[24];
    std::snprintf(tag, sizeof tag, "cm %u/%u/%u", nsg[0], nsg[1], nsg[2]);
    try {
        const double ms = run_ms(reps, run);
        line(tag, ms, rel_diff(ref, dQc));
        std::printf("        rel diff dK %.2e dV %.2e\n", rel_diff(dK.to_host_vector_fp16(), dKc),
                    rel_diff(dV.to_host_vector_fp16(), dVc));
    } catch (const std::exception& e) {
        std::printf("  bwd   %-12s failed: %s\n", tag, e.what());
    }
}

}  // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    brotensor::init();
    if (!brotensor::is_available(Device::CUDA)) {
        std::printf("no CUDA device - skipping\n");
        return 0;
    }
    g_dev = Device::CUDA;
    std::printf("bench_cm_vs_mma (device=%s)\n", brotensor::device_name(g_dev));
    bt_bench::spin_up();
    const int shapes[][3] = {
        {4096, 4096, 4096}, {2048, 4096, 4096}, {512, 4096, 4096}, {4096, 11008, 4096}, {256, 3072, 768},
    };
    for (const auto& s : shapes) bench_shape(s[0], s[1], s[2]);
    const int convs[][5] = {
        {1, 512, 512, 64, 64}, {2, 320, 320, 64, 64}, {1, 128, 128, 256, 256}, {2, 1280, 1280, 16, 16},
    };
    for (const auto& c : convs) bench_conv(c[0], c[1], c[2], c[3], c[4]);
    const int flashes[][3] = {{4096, 32, 128}, {2048, 16, 64}, {1024, 32, 128}, {8192, 8, 128}};
    for (const auto& f : flashes) bench_flash(f[0], f[1], f[2]);
    for (const auto& f : flashes) bench_flash_bwd(f[0], f[1], f[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "bench_cm_vs_mma: %s\n", e.what());
    return 1;
}
