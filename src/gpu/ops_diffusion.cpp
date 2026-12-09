// The diffusion helpers on every GPU backend: the sampler steps (DDIM, Euler,
// DPM++ 2M), the sinusoidal timestep embedding, the image preprocessing
// helpers (MirKind::Sampler) and Philox 4x32-10 noise (MirKind::Philox).
// Contracts follow the CPU reference (src/cpu/diffusion_samplers.cpp,
// noise.cpp, image_preproc.cpp): the sampler steps take FP32 / FP16 / BF16
// with FP32 arithmetic and overwrite their outputs; the scalar coefficients
// are computed here exactly as the CPU computes them; noise fills a
// pre-sized FP32 Y with the same draws as every other backend.

#include "common.h"
#include "ops.h"

#include <brotensor/detail/dispatch.h>

#include <algorithm>
#include <cmath>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

struct Sampler {
    const void *x = nullptr, *e = nullptr, *p = nullptr, *y = nullptr, *z = nullptr;
    std::uint32_t n = 0, dim = 0, half = 0, hw = 0, c = 0;
    float k0 = 0, k1 = 0, k2 = 0, k3 = 0;
};

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

// Resizes an output on the input's device.
void ensure_on(Tensor& t, Device dev, int r, int c, Dtype dt) {
    if (t.data == nullptr) t.device = dev;
    ensure(t, r, c, dt);
}

void same_shape(const char* op, const Tensor& a, const Tensor& b) {
    need(op, a.rows == b.rows && a.cols == b.cols, "shape mismatch");
}

void run_sampler(const char* op, Device dev, Dtype dt, std::uint32_t mode, const Sampler& s,
                 Dtype in_dt = Dtype::FP32) {
    if (s.n == 0) return;
    int lanes = 1;
    if (mode == SMP_DDIM || mode == SMP_EULER || mode == SMP_DPMPP_2M) {
        const std::uint32_t check_n = s.n >= 8u ? 0u : s.n;
        lanes = kernels::vec_lanes(dt, check_n, addr(s.x), addr(s.e), addr(s.p), addr(s.y));
        if (mode == SMP_DPMPP_2M) lanes = std::min(lanes, kernels::vec_lanes(dt, check_n, addr(s.z)));
    }
    const MirKey key{MirKind::Sampler, mode, dt, in_dt, static_cast<std::uint8_t>(lanes)};
    launch_args(launch_1d(op, dev, key, kernels::groups_1d(s.n, lanes)), {s.x, s.e, s.p, s.y, s.z},
                {static_cast<std::int32_t>(s.n), static_cast<std::int32_t>(s.dim), static_cast<std::int32_t>(s.half),
                 static_cast<std::int32_t>(s.hw), static_cast<std::int32_t>(s.c)},
                {s.k0, s.k1, s.k2, s.k3});
}

void run_philox(const char* op, std::uint32_t mode, std::uint64_t key, std::uint64_t counter, float p, float lo,
                float hi, Tensor& Y) {
    need(op, Y.dtype == Dtype::FP32, "Y must be FP32");
    need(op, Y.rows >= 0 && Y.cols >= 0, "Y has negative dimension");
    const std::uint64_t n = static_cast<std::uint64_t>(Y.rows) * static_cast<std::uint64_t>(Y.cols);
    need(op, n == 0 || Y.data != nullptr, "Y is uncommitted; pre-allocate before calling");
    if (n == 0) return;
    const std::uint32_t gx = static_cast<std::uint32_t>(std::min<std::uint64_t>((n + 255u) / 256u, 65535u));
    auto lo32 = [](std::uint64_t v) { return static_cast<std::int32_t>(v); };
    auto hi32 = [](std::uint64_t v) { return static_cast<std::int32_t>(v >> 32); };
    launch_args(launch_1d(op, Y.device, MirKey{MirKind::Philox, mode}, gx), {Y.data},
                {lo32(key), hi32(key), lo32(counter), hi32(counter), lo32(n), hi32(n)}, {p, lo, hi});
}

}  // namespace

// ─── sampler steps ─────────────────────────────────────────────────────────

void ddim_step(const Tensor& x_t, const Tensor& eps_pred, float alpha_t, float alpha_prev, float sigma_t,
               Tensor& x_prev) {
    constexpr const char* op = "ddim_step";
    require_fp(x_t.dtype, op);
    need(op, eps_pred.dtype == x_t.dtype, "x_t and eps_pred must have the same dtype");
    same_shape(op, x_t, eps_pred);
    ensure_on(x_prev, x_t.device, x_t.rows, x_t.cols, x_t.dtype);
    const float sqrt_alpha_t = std::sqrt(alpha_t);
    Sampler s;
    s.x = x_t.data; s.e = eps_pred.data; s.y = x_prev.data;
    s.n = count32(x_t, op);
    s.k0 = std::sqrt(std::max(0.0f, alpha_prev));
    s.k1 = sqrt_alpha_t > 0.0f ? 1.0f / sqrt_alpha_t : 0.0f;
    s.k2 = std::sqrt(std::max(0.0f, 1.0f - alpha_t));
    s.k3 = std::sqrt(std::max(0.0f, 1.0f - alpha_prev - sigma_t * sigma_t));
    run_sampler(op, x_t.device, x_t.dtype, SMP_DDIM, s);
}

void euler_step(const Tensor& x_t, const Tensor& eps_pred, float sigma_t, float sigma_prev, Tensor& x_prev) {
    constexpr const char* op = "euler_step";
    require_fp(x_t.dtype, op);
    need(op, eps_pred.dtype == x_t.dtype, "x_t and eps_pred must have the same dtype");
    same_shape(op, x_t, eps_pred);
    ensure_on(x_prev, x_t.device, x_t.rows, x_t.cols, x_t.dtype);
    Sampler s;
    s.x = x_t.data; s.e = eps_pred.data; s.y = x_prev.data;
    s.n = count32(x_t, op);
    s.k0 = sigma_prev - sigma_t;
    run_sampler(op, x_t.device, x_t.dtype, SMP_EULER, s);
}

void dpmpp_2m_step(const Tensor& x_t, const Tensor& eps_pred, const Tensor& x0_prev, float sigma_t, float c_xt,
                   float c_x0t, float c_x0prev, Tensor& x_prev, Tensor& x0_out) {
    constexpr const char* op = "dpmpp_2m_step";
    require_fp(x_t.dtype, op);
    need(op, eps_pred.dtype == x_t.dtype && x0_prev.dtype == x_t.dtype, "all inputs must have the same dtype");
    same_shape(op, x_t, eps_pred);
    same_shape(op, x_t, x0_prev);
    ensure_on(x_prev, x_t.device, x_t.rows, x_t.cols, x_t.dtype);
    ensure_on(x0_out, x_t.device, x_t.rows, x_t.cols, x_t.dtype);
    Sampler s;
    s.x = x_t.data; s.e = eps_pred.data; s.p = x0_prev.data; s.y = x_prev.data; s.z = x0_out.data;
    s.n = count32(x_t, op);
    s.k0 = sigma_t; s.k1 = c_xt; s.k2 = c_x0t; s.k3 = c_x0prev;
    run_sampler(op, x_t.device, x_t.dtype, SMP_DPMPP_2M, s);
}

// Y (N, dim) in Y's dtype when it already is FP32 / FP16 / BF16, else in the
// timesteps' dtype (the CPU rule).
void timestep_embedding(const Tensor& timesteps, int dim, float max_period, Tensor& Y) {
    constexpr const char* op = "timestep_embedding";
    require_fp(timesteps.dtype, op);
    need(op, timesteps.cols == 1, "timesteps must be (N,1)");
    need(op, dim > 0, "dim must be positive");
    const Dtype out = is_float(Y.dtype) ? Y.dtype : timesteps.dtype;
    ensure_on(Y, timesteps.device, timesteps.rows, dim, out);
    Sampler s;
    s.x = timesteps.data; s.y = Y.data;
    s.n = count32(Y, op);
    s.dim = static_cast<std::uint32_t>(dim);
    s.half = static_cast<std::uint32_t>(dim / 2);
    s.k0 = std::log(max_period);
    run_sampler(op, timesteps.device, out, SMP_TIMESTEP_EMB, s, timesteps.dtype);
}

// ─── image preprocessing ───────────────────────────────────────────────────

void image_normalize(const Tensor& X, const Tensor& mean, const Tensor& std_, int N, int C, int H, int W, Tensor& Y) {
    constexpr const char* op = "image_normalize";
    require_fp(X.dtype, op);
    need(op, mean.dtype == Dtype::FP32 && std_.dtype == Dtype::FP32, "mean / std must be FP32");
    need(op, mean.size() == C && std_.size() == C, "mean/std must have C elements");
    const long long cols = static_cast<long long>(C) * H * W;
    need(op, X.rows == N && X.cols == cols, "X shape mismatch");
    ensure_on(Y, X.device, N, static_cast<int>(cols), Dtype::FP32);
    Sampler s;
    s.e = mean.data; s.p = std_.data; s.y = Y.data;
    s.n = count32(Y, op);
    s.hw = static_cast<std::uint32_t>(H * W);
    s.c = static_cast<std::uint32_t>(C);
    Tensor xf;
    if (X.dtype != Dtype::FP32) {   // FP32 output: widen first, then normalise
        xf = Tensor::empty_on(X.device, X.rows, X.cols, Dtype::FP32);
        gpu::cast(X, xf, Dtype::FP32);
    }
    s.x = X.dtype == Dtype::FP32 ? X.data : xf.data;
    run_sampler(op, X.device, Dtype::FP32, SMP_IMAGE_NORM, s);
}

// `src` is a device address of N*H*W*C bytes, e.g. the data of an INT8 tensor
// the image bytes were uploaded to.
void image_u8_to_f32_nhwc_to_nchw(const std::uint8_t* src, int N, int H, int W, int C, float scale, float bias,
                                  Tensor& Y) {
    constexpr const char* op = "image_u8_to_f32_nhwc_to_nchw";
    need(op, N >= 0 && H >= 0 && W >= 0 && C >= 0, "negative dim");
    need(op, src != nullptr || static_cast<long long>(N) * H * W * C == 0, "src is null");
    ensure(Y, N, C * H * W, Dtype::FP32);
    if (Y.size() == 0) return;
    Sampler s;
    s.x = src; s.y = Y.data;
    s.n = count32(Y, op);
    s.hw = static_cast<std::uint32_t>(H * W);
    s.c = static_cast<std::uint32_t>(C);
    s.k0 = scale; s.k1 = bias;
    run_sampler(op, Y.device, Dtype::FP32, SMP_U8_NHWC, s);
}

// ─── noise ─────────────────────────────────────────────────────────────────

void randn(std::uint64_t key, std::uint64_t counter, Tensor& Y) {
    run_philox("randn", RNG_NORMAL, key, counter, 0, 0, 0, Y);
}

void rand_uniform(std::uint64_t key, std::uint64_t counter, Tensor& Y) {
    run_philox("rand_uniform", RNG_UNIFORM, key, counter, 0, 0, 0, Y);
}

void rand_bernoulli(float p, std::uint64_t key, std::uint64_t counter, Tensor& Y) {
    need("rand_bernoulli", p >= 0.0f && p <= 1.0f, "p must be in [0, 1]");
    run_philox("rand_bernoulli", RNG_BERNOULLI, key, counter, p, 0, 0, Y);
}

void randn_truncated(float lo, float hi, std::uint64_t key, std::uint64_t counter, Tensor& Y) {
    need("randn_truncated", lo < hi, "lo must be < hi");
    run_philox("randn_truncated", RNG_TRUNCATED, key, counter, 0, lo, hi, Y);
}

void fill_vtable_diffusion(detail::OpsVTable& v) {
    fill(v.ddim_step, &gpu::ddim_step);
    fill(v.euler_step, &gpu::euler_step);
    fill(v.dpmpp_2m_step, &gpu::dpmpp_2m_step);
    fill(v.timestep_embedding, &gpu::timestep_embedding);
    fill(v.image_normalize, &gpu::image_normalize);
    fill(v.image_u8_to_f32_nhwc_to_nchw, &gpu::image_u8_to_f32_nhwc_to_nchw);
    fill(v.randn, &gpu::randn);
    fill(v.rand_uniform, &gpu::rand_uniform);
    fill(v.rand_bernoulli, &gpu::rand_bernoulli);
    fill(v.randn_truncated, &gpu::randn_truncated);
}

}  // namespace brotensor::gpu
