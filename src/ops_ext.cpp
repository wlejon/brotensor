// brotensor public op wrappers — extended math, reductions, N-D permute, 3D video VAE,
// GGUF Q4_0/Q5_0/Q5_K unified ops, and PyTorch-compatible MT19937 randn_torch.

#include <brotensor/ops.h>
#include <brotensor/tensor.h>
#include <brotensor/detail/dispatch.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace brotensor {

void sub_inplace(Tensor& y, const Tensor& x) {
    const auto& v = detail::dispatch(y, x);
    if (!v.sub_inplace) detail::throw_not_implemented("sub_inplace", y.device);
    v.sub_inplace(y, x);
}

void max_inplace(Tensor& y, const Tensor& x) {
    const auto& v = detail::dispatch(y, x);
    if (!v.max_inplace) detail::throw_not_implemented("max_inplace", y.device);
    v.max_inplace(y, x);
}

void min_inplace(Tensor& y, const Tensor& x) {
    const auto& v = detail::dispatch(y, x);
    if (!v.min_inplace) detail::throw_not_implemented("min_inplace", y.device);
    v.min_inplace(y, x);
}

void sqrt_forward(const Tensor& x, Tensor& y) {
    const auto& v = detail::dispatch(x, y);
    if (!v.sqrt_forward) detail::throw_not_implemented("sqrt_forward", x.device);
    detail::adopt_output(y, x.device);
    v.sqrt_forward(x, y);
}

void abs_forward(const Tensor& x, Tensor& y) {
    const auto& v = detail::dispatch(x, y);
    if (!v.abs_forward) detail::throw_not_implemented("abs_forward", x.device);
    detail::adopt_output(y, x.device);
    v.abs_forward(x, y);
}

void neg_forward(const Tensor& x, Tensor& y) {
    const auto& v = detail::dispatch(x, y);
    if (!v.neg_forward) detail::throw_not_implemented("neg_forward", x.device);
    detail::adopt_output(y, x.device);
    v.neg_forward(x, y);
}

void pow_scalar_forward(const Tensor& x, float exponent, Tensor& y) {
    const auto& v = detail::dispatch(x, y);
    if (!v.pow_scalar_forward) detail::throw_not_implemented("pow_scalar_forward", x.device);
    detail::adopt_output(y, x.device);
    v.pow_scalar_forward(x, exponent, y);
}

void broadcast_binary(const Tensor& A, const Tensor& B, int op, Tensor& Y) {
    const auto& v = detail::dispatch(A, B, Y);
    if (!v.broadcast_binary) detail::throw_not_implemented("broadcast_binary", A.device);
    detail::adopt_output(Y, A.device);
    v.broadcast_binary(A, B, op, Y);
}

void where_forward(const Tensor& Cond, const Tensor& A, const Tensor& B, Tensor& Y) {
    const auto& v = detail::dispatch(Cond, A, B, Y);
    if (!v.where_forward) detail::throw_not_implemented("where_forward", Cond.device);
    detail::adopt_output(Y, Cond.device);
    v.where_forward(Cond, A, B, Y);
}

void mean_rows(const Tensor& X, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.mean_rows) detail::throw_not_implemented("mean_rows", X.device);
    detail::adopt_output(Y, X.device);
    v.mean_rows(X, Y);
}

void mean_cols(const Tensor& X, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.mean_cols) detail::throw_not_implemented("mean_cols", X.device);
    detail::adopt_output(Y, X.device);
    v.mean_cols(X, Y);
}

void max_rows(const Tensor& X, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.max_rows) detail::throw_not_implemented("max_rows", X.device);
    detail::adopt_output(Y, X.device);
    v.max_rows(X, Y);
}

void min_rows(const Tensor& X, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.min_rows) detail::throw_not_implemented("min_rows", X.device);
    detail::adopt_output(Y, X.device);
    v.min_rows(X, Y);
}

void permute_forward(const Tensor& X, const int* dims, const int* perm, int ndim, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.permute_forward) detail::throw_not_implemented("permute_forward", X.device);
    detail::adopt_output(Y, X.device);
    v.permute_forward(X, dims, perm, ndim, Y);
}

void pad3d_forward(const Tensor& X, int N, int C, int T, int H, int W,
                   int pt0, int pt1, int ph0, int ph1, int pw0, int pw1, int mode, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.pad3d_forward) detail::throw_not_implemented("pad3d_forward", X.device);
    detail::adopt_output(Y, X.device);
    v.pad3d_forward(X, N, C, T, H, W, pt0, pt1, ph0, ph1, pw0, pw1, mode, Y);
}

void upsample_nearest_3d(const Tensor& X, int N, int C, int T, int H, int W,
                         int st, int sh, int sw, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.upsample_nearest_3d) detail::throw_not_implemented("upsample_nearest_3d", X.device);
    detail::adopt_output(Y, X.device);
    v.upsample_nearest_3d(X, N, C, T, H, W, st, sh, sw, Y);
}

void downsample_avg_3d(const Tensor& X, int N, int C, int T, int H, int W,
                       int st, int sh, int sw, Tensor& Y) {
    const auto& v = detail::dispatch(X, Y);
    if (!v.downsample_avg_3d) detail::throw_not_implemented("downsample_avg_3d", X.device);
    detail::adopt_output(Y, X.device);
    v.downsample_avg_3d(X, N, C, T, H, W, st, sh, sw, Y);
}

void dequant_gguf_to_fp16(const Tensor& Wq, Tensor& W_fp16) {
    detail::check_quant_cols("dequant_gguf_to_fp16", Wq, "Wq");
    const auto& v = detail::dispatch(Wq, W_fp16);
    if (!v.dequant_gguf_to_fp16) detail::throw_not_implemented("dequant_gguf_to_fp16", Wq.device);
    detail::adopt_output(W_fp16, Wq.device);
    v.dequant_gguf_to_fp16(Wq, W_fp16);
}

void linear_forward_batched_gguf_fp16(const Tensor& Wq, const Tensor* bias,
                                      const Tensor& X_BD, Tensor& Y_BD) {
    detail::check_quant_cols("linear_forward_batched_gguf_fp16", Wq, "Wq");
    const auto& v = detail::dispatch_with_opts(Wq, X_BD, {bias, &Y_BD});
    if (!v.linear_forward_batched_gguf_fp16) {
        detail::throw_not_implemented("linear_forward_batched_gguf_fp16", Wq.device);
    }
    detail::adopt_output(Y_BD, Wq.device);
    v.linear_forward_batched_gguf_fp16(Wq, bias, X_BD, Y_BD);
}

// PyTorch CPU Generator (at::mt19937 + ATen normal_fill_16 Box-Muller)
void randn_torch(uint64_t seed, Tensor& out) {
    const std::size_t n = static_cast<std::size_t>(out.size());
    if (n == 0) return;
    if (out.dtype != Dtype::FP32 && out.dtype != Dtype::FP16 && out.dtype != Dtype::BF16) {
        throw std::runtime_error("brotensor: randn_torch: out must be FP32, FP16, or BF16");
    }

    std::mt19937 eng(static_cast<std::uint32_t>(seed));
    auto next_uniform = [&eng]() -> float {
        return static_cast<float>(eng() & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };
    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
    std::vector<float> data(n);

    if (n < 16) {
        // Scalar fallback for tiny tensors (< 16 elements): ATen's normal_fill
        // uses pairs (u1, u2) -> (r*cos, r*sin).
        for (std::size_t i = 0; i < n; i += 2) {
            const float u1 = 1.0f - next_uniform();
            const float u2 = next_uniform();
            const float r = std::sqrt(-2.0f * std::log(u1));
            const float theta = static_cast<float>(kTwoPi * static_cast<double>(u2));
            data[i] = r * std::cos(theta);
            if (i + 1 < n) data[i + 1] = r * std::sin(theta);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) data[i] = next_uniform();
        auto fill16 = [kTwoPi](float* d) {
            for (int j = 0; j < 8; ++j) {
                const float u1 = 1.0f - d[j];
                const float u2 = d[j + 8];
                const float radius = std::sqrt(-2.0f * std::log(u1));
                const float theta = static_cast<float>(kTwoPi * static_cast<double>(u2));
                d[j]     = radius * std::cos(theta);
                d[j + 8] = radius * std::sin(theta);
            }
        };
        for (std::size_t i = 0; i + 16 <= n; i += 16) fill16(data.data() + i);
        if (n % 16 != 0) {
            float* tail = data.data() + n - 16;
            for (int j = 0; j < 16; ++j) tail[j] = next_uniform();
            fill16(tail);
        }
    }

    if (out.dtype == Dtype::FP32) {
        out.copy_from_host_raw(data.data(), n * sizeof(float));
    } else if (out.dtype == Dtype::FP16) {
        std::vector<uint16_t> h16(n);
        for (std::size_t i = 0; i < n; ++i) h16[i] = fp32_to_fp16_bits(data[i]);
        out.copy_from_host_raw(h16.data(), n * sizeof(uint16_t));
    } else {
        std::vector<uint16_t> b16(n);
        for (std::size_t i = 0; i < n; ++i) b16[i] = fp32_to_bf16_bits(data[i]);
        out.copy_from_host_raw(b16.data(), n * sizeof(uint16_t));
    }
}

}  // namespace brotensor
