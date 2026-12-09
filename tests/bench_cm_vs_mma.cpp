// Hand-run microbench (not a ctest): on CUDA, the FP16 NT GEMM through
// gpu::gemm (CUDA's own tensor-core kernels) against the single-source
// cooperative-matrix GEMM (MirKind::GemmCm, the Vulkan / Metal kernel)
// lowered to PTX wmma and launched through gpu::launch in each of its tile
// configurations. Reports ms and GFLOP/s = 2 M N K / time per variant.

#include "../src/gpu/conv.h"
#include "../src/gpu/launch.h"
#include "../src/kernels/mir_key.h"
#include "../src/kernels/op_codes.h"

#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include "bench_helpers.h"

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
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "bench_cm_vs_mma: %s\n", e.what());
    return 1;
}
