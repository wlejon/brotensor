// NCHW normalisations on every GPU backend: GroupNorm forward (split
// statistics + apply, optionally fused with SiLU) and backward (stats,
// per-channel sums, dX, dGamma / dBeta summed over the batch: no atomics; dX
// overwritten, dGamma / dBeta accumulated), BatchNorm inference with running
// statistics, per-pixel L2 normalise over channels, and training-mode
// BatchNorm forward / backward (FP32). Kernels: src/kernels/mir_gnorm.cpp.

#include "common.h"
#include "gnorm_plan.h"
#include "ops.h"

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

struct GnArgs {
    const void* x = nullptr;
    void* y = nullptr;
    const void* g = nullptr;
    const void* b = nullptr;
    void* part = nullptr;
    void* rm = nullptr;
    void* rv = nullptr;
    std::uint32_t tile = 0, hw = 0, cpg = 0, groups = 0, splits = 0, chunk = 0, total = 0, c = 0;
    float eps = 0.0f;
};

std::int32_t i32(std::uint32_t v) { return static_cast<std::int32_t>(v); }

void dispatch_gn(const char* op, Device dev, std::uint32_t mode, Dtype dt, bool silu, int lanes, std::uint32_t gx,
                 std::uint32_t gy, const GnArgs& a) {
    Launch l = launch_1d(op, dev,
                         MirKey{MirKind::Gnorm, mode, dt, dt, static_cast<std::uint8_t>(lanes), Dtype::FP32,
                                static_cast<std::uint8_t>(silu ? 1u : 0u)},
                         gx);
    l.grid.y = gy;
    launch_args(l, {a.x, a.y, a.g, a.b, a.part, a.rm, a.rv},
                {i32(a.tile), i32(a.hw), i32(a.cpg), i32(a.groups), i32(a.splits), i32(a.chunk), i32(a.total),
                 i32(a.c)},
                {a.eps});
}

GnArgs gn_stats(const char* op, Device dev, const void* x, Dtype dt, int n, int c, int hw, int groups, float eps,
                Tensor& part) {
    const GnStatsPlan sp = plan_gn_stats(op, n, c, hw, groups);
    part = Tensor::empty_on(dev, static_cast<int>(sp.tiles * sp.splits * 3u), 1, Dtype::FP32);
    GnArgs pc{};
    pc.x = x;
    pc.part = part.data;
    pc.tile = sp.tile;
    pc.hw = sp.hw;
    pc.cpg = sp.cpg;
    pc.groups = sp.groups;
    pc.splits = sp.splits;
    pc.chunk = sp.chunk;
    pc.eps = eps;
    const int lanes = gn_vec4_lanes(dt, pc.hw, pc.chunk, addr(x));
    dispatch_gn(op, dev, GN_STATS, dt, false, lanes, pc.splits, sp.tiles, pc);
    return pc;
}

}  // namespace

void group_norm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta, int N, int C, int H, int W,
                        int num_groups, float eps, Tensor& Y) {
    constexpr const char* op = "group_norm_forward";
    const long long cols = check_group_norm_fwd(op, X, gamma, beta, N, C, H, W, num_groups, Y);
    if (N == 0 || cols == 0) return;
    group_norm(op, X.device, X.data, gamma.data, beta.data, Y.data, X.dtype, N, C, H * W, num_groups, eps, false);
}

void group_norm_backward(const Tensor& X, const Tensor& gamma, const Tensor& dY, int N, int C, int H, int W,
                         int num_groups, float eps, Tensor& dX, Tensor& dGamma, Tensor& dBeta) {
    constexpr const char* op = "group_norm_backward";
    if (!prepare_group_norm_bwd(op, X, gamma, dY, N, C, H, W, num_groups, dX, dGamma, dBeta)) return;
    const Dtype dt = X.dtype;
    const Device dev = X.device;
    Tensor part;
    GnArgs pc = gn_stats(op, dev, X.data, dt, N, C, H * W, num_groups, eps, part);
    Tensor sums = Tensor::empty_on(dev, N * C * 2, 1, Dtype::FP32);
    Tensor stats = Tensor::empty_on(dev, N * num_groups * 2, 1, Dtype::FP32);
    pc.y = dX.data;
    pc.g = gamma.data;
    pc.b = dY.data;
    pc.rm = sums.data;
    pc.rv = stats.data;
    pc.c = static_cast<std::uint32_t>(C);
    pc.total = static_cast<std::uint32_t>(N);
    dispatch_gn(op, dev, GN_BWD_CH, dt, false, 1, static_cast<std::uint32_t>(C), static_cast<std::uint32_t>(N), pc);
    dispatch_gn(op, dev, GN_BWD_DX, dt, false, 1, gn_apply_gx(pc.tile), static_cast<std::uint32_t>(N * num_groups),
                pc);
    pc.y = dGamma.data;
    pc.g = dBeta.data;
    dispatch_gn(op, dev, GN_BWD_PARAM, dt, false, 1, kernels::groups_1d(static_cast<std::uint32_t>(C), 1), 1, pc);
}

namespace {

void batch_norm_inference(const Tensor& X, const Tensor& gamma, const Tensor& beta, const Tensor& running_mean,
                          const Tensor& running_var, int N, int C, int H, int W, float eps, Tensor& Y) {
    constexpr const char* op = "batch_norm_inference";
    const long long cols = prepare_batch_norm_infer(op, X, gamma, beta, running_mean, running_var, N, C, H, W, Y);
    if (N == 0 || cols == 0) return;
    GnArgs pc{};
    pc.x = X.data;
    pc.y = Y.data;
    pc.g = gamma.data;
    pc.b = beta.data;
    pc.rm = running_mean.data;
    pc.rv = running_var.data;
    pc.hw = static_cast<std::uint32_t>(H * W);
    pc.c = static_cast<std::uint32_t>(C);
    pc.total = static_cast<std::uint32_t>(N * cols);
    pc.eps = eps;
    dispatch_gn(op, X.device, GN_BN_INFER, X.dtype, false, 1, kernels::groups_1d(pc.total, 1), 1, pc);
}

void l2_normalize_nchw_forward(const Tensor& X, int N, int C, int H, int W, float eps, Tensor& Y) {
    constexpr const char* op = "l2_normalize_nchw_forward";
    prepare_l2_norm_nchw(op, X, N, C, H, W, Y);
    if (N == 0) return;
    GnArgs pc{};
    pc.x = X.data;
    pc.y = Y.data;
    pc.hw = static_cast<std::uint32_t>(H * W);
    pc.c = static_cast<std::uint32_t>(C);
    pc.total = static_cast<std::uint32_t>(N * H * W);
    pc.eps = eps;
    dispatch_gn(op, X.device, GN_L2_NCHW, X.dtype, false, 1, kernels::groups_1d(pc.total, 1), 1, pc);
}

void bnorm(const char* op, Device dev, std::uint32_t mode, int C, std::initializer_list<const void*> ptrs, int N,
           int hw, float eps, float momentum) {
    launch_args(launch_1d(op, dev, MirKey{MirKind::Bnorm, mode}, bn_groups(C)), ptrs, {N, C, hw}, {eps, momentum});
}

void batch_norm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta, Tensor& running_mean,
                        Tensor& running_var, int N, int C, int H, int W, float eps, float momentum, Tensor& Y,
                        Tensor& saved_mean, Tensor& saved_rstd) {
    constexpr const char* op = "batch_norm_forward";
    const long long cols = prepare_batch_norm_fwd(op, X, gamma, beta, running_mean, running_var, N, C, H, W, Y,
                                                  saved_mean, saved_rstd);
    if (N == 0 || cols == 0) return;
    bnorm(op, X.device, BN_TRAIN_FWD, C,
          {X.data, Y.data, gamma.data, beta.data, running_mean.data, running_var.data, saved_mean.data,
           saved_rstd.data, nullptr, nullptr, nullptr},
          N, H * W, eps, momentum);
}

void batch_norm_backward(const Tensor& X, const Tensor& gamma, const Tensor& saved_mean, const Tensor& saved_rstd,
                         const Tensor& dY, int N, int C, int H, int W, Tensor& dX, Tensor& dGamma, Tensor& dBeta) {
    constexpr const char* op = "batch_norm_backward";
    const long long cols =
        prepare_batch_norm_bwd(op, X, gamma, saved_mean, saved_rstd, dY, N, C, H, W, dX, dGamma, dBeta);
    if (N == 0 || cols == 0) return;
    bnorm(op, X.device, BN_TRAIN_BWD, C,
          {X.data, dX.data, gamma.data, nullptr, nullptr, nullptr, saved_mean.data, saved_rstd.data, dY.data,
           dGamma.data, dBeta.data},
          N, H * W, 0.0f, 0.0f);
}

}  // namespace

void group_norm(const char* op, Device dev, const void* x, const void* gamma, const void* beta, void* y, Dtype dt,
                int n, int c, int hw, int groups, float eps, bool silu) {
    const std::uint64_t tiles = std::uint64_t(n) * groups;
    const std::uint64_t tile = std::uint64_t(c / groups) * hw;
    if (tiles == 0 || tile == 0) return;
    Tensor part;
    GnArgs pc = gn_stats(op, dev, x, dt, n, c, hw, groups, eps, part);
    pc.y = y;
    pc.g = gamma;
    pc.b = beta;
    const int lanes = gn_vec4_lanes(dt, pc.hw, pc.chunk, addr(x), addr(y));
    dispatch_gn(op, dev, GN_APPLY, dt, silu, lanes, gn_apply_gx(tile), static_cast<std::uint32_t>(tiles), pc);
}

void group_norm_silu_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta, int N, int C, int H, int W,
                             int num_groups, float eps, Tensor& Y) {
    constexpr const char* op = "group_norm_silu_forward";
    const long long cols = check_group_norm_fwd(op, X, gamma, beta, N, C, H, W, num_groups, Y);
    if (N == 0 || cols == 0) return;
    group_norm(op, X.device, X.data, gamma.data, beta.data, Y.data, X.dtype, N, C, H * W, num_groups, eps, true);
}

void fill_vtable_gnorm(detail::OpsVTable& v) {
    fill(v.group_norm_forward, &group_norm_forward);
    fill(v.group_norm_backward, &group_norm_backward);
    fill(v.batch_norm_inference, &batch_norm_inference);
    fill(v.batch_norm_forward, &batch_norm_forward);
    fill(v.batch_norm_backward, &batch_norm_backward);
    fill(v.l2_normalize_nchw_forward, &l2_normalize_nchw_forward);
}

}  // namespace brotensor::gpu
