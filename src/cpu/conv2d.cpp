// ─── CPU conv2d ops (CHUNK 3) ──────────────────────────────────────────────
//
// FP32 scalar host implementations of the direct convolutions, the GPU
// backends' reference.
//
// Memory layout (matches the GPU exactly):
//   X   : NCHW              — ((n*C_in  + c_in)  * H     + h)     * W     + w
//   Y   : NCHW              — ((n*C_out + c_out) * H_out + h_out) * W_out + w_out
//   Wt  : OIHW (grouped)    — ((c_out*Cg_in + c_in_local) * kH + kh) * kW + kw
//         where Cg_in = C_in/groups is the per-group input-channel count.
//   bias: (C_out, 1), optional (may be null)
//
// Groups convention: output channel c_out belongs to group g = c_out/Cg_out;
// that group's absolute input channels start at g*Cg_in (Cg_in channels wide).
//
// Output-size formula (identical to the GPU):
//   H_out = (H + 2*pad_h - dil_h*(kH-1) - 1) / stride_h + 1
//   W_out = (W + 2*pad_w - dil_w*(kW-1) - 1) / stride_w + 1
//
// ACCUMULATION (matches the GPU kernels):
//   conv2d_forward         — Y  OVERWRITTEN (kernel stores acc directly).
//   conv2d_backward_input  — dX OVERWRITTEN.
//   conv2d_backward_weight — dWt ACCUMULATES (+=); GPU folds an FP32 scratch
//                            into the caller's dWt. Caller zeros dWt first.
//   conv2d_backward_bias   — dB ACCUMULATES (+=); GPU folds an FP32 scratch
//                            into the caller's dB. Caller zeros dB first.

#include <brotensor/tensor.h>
#include <brotensor/detail/cpu/thread_pool.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace brotensor::detail::cpu {

namespace {

inline std::int64_t tensor_numel(const ::brotensor::Tensor& t) {
    return static_cast<std::int64_t>(t.rows) * static_cast<std::int64_t>(t.cols);
}

inline std::int64_t checked_prod(const char* op, std::initializer_list<std::int64_t> dims) {
    std::int64_t acc = 1;
    for (std::int64_t d : dims) {
        if (d < 0) throw std::runtime_error(std::string(op) + ": negative dimension");
    }
    for (std::int64_t d : dims) {
        if (d == 0) return 0;
        if (acc > std::numeric_limits<std::int64_t>::max() / d) {
            throw std::runtime_error(std::string(op) + ": dimension product overflow");
        }
        acc *= d;
    }
    return acc;
}

inline void check_groups(const char* op, int C_in, int C_out, int groups) {
    if (C_in <= 0 || C_out <= 0 || groups < 1 || C_in % groups != 0 || C_out % groups != 0) {
        throw std::runtime_error(
            std::string(op) +
            ": groups must be >=1 and divide both C_in and C_out");
    }
}

inline void check_conv_params(const char* op, int N, int H, int W, int kH, int kW,
                              int stride_h, int stride_w, int pad_h, int pad_w,
                              int dil_h, int dil_w) {
    if (N < 0 || H <= 0 || W <= 0) {
        throw std::runtime_error(std::string(op) + ": invalid N/H/W dimension");
    }
    if (kH < 1 || kW < 1 || stride_h < 1 || stride_w < 1 || dil_h < 1 || dil_w < 1 ||
        pad_h < 0 || pad_w < 0) {
        throw std::runtime_error(
            std::string(op) + ": kernel, stride and dilation must be >=1 and padding >=0");
    }
}

inline int out_dim(const char* op, int in, int pad, int dil, int k, int stride) {
    const std::int64_t num = static_cast<std::int64_t>(in) + 2 * static_cast<std::int64_t>(pad)
                           - static_cast<std::int64_t>(dil) * static_cast<std::int64_t>(k - 1) - 1;
    if (num < 0) {
        throw std::runtime_error(std::string(op) + ": non-positive output shape");
    }
    const std::int64_t out = num / static_cast<std::int64_t>(stride) + 1;
    if (out <= 0 || out > std::numeric_limits<int>::max()) {
        throw std::runtime_error(std::string(op) + ": output dimension out of range");
    }
    return static_cast<int>(out);
}

} // namespace

void conv2d_forward(const ::brotensor::Tensor& X,
                    const ::brotensor::Tensor& Wt,
                    const ::brotensor::Tensor* bias,
                    int N, int C_in, int H, int W,
                    int C_out, int kH, int kW,
                    int stride_h, int stride_w,
                    int pad_h, int pad_w,
                    int dil_h, int dil_w,
                    int groups,
                    ::brotensor::Tensor& Y) {
    if (Wt.dtype != X.dtype) {
        throw std::runtime_error("conv2d_forward: Wt dtype must match X");
    }
    if (bias && bias->dtype != X.dtype) {
        throw std::runtime_error("conv2d_forward: bias dtype must match X");
    }
    check_groups("conv2d_forward", C_in, C_out, groups);
    check_conv_params("conv2d_forward", N, H, W, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    const int Cg_in  = C_in  / groups;
    const int Cg_out = C_out / groups;
    const int H_out = out_dim("conv2d_forward", H, pad_h, dil_h, kH, stride_h);
    const int W_out = out_dim("conv2d_forward", W, pad_w, dil_w, kW, stride_w);
    const std::int64_t need_x = checked_prod("conv2d_forward", {N, C_in, H, W});
    const std::int64_t need_w = checked_prod("conv2d_forward", {C_out, Cg_in, kH, kW});
    const std::int64_t out_cols_64 = checked_prod("conv2d_forward", {C_out, H_out, W_out});
    if (out_cols_64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("conv2d_forward: output columns overflow int");
    }
    (void)checked_prod("conv2d_forward", {N, out_cols_64});
    if (tensor_numel(X) < need_x) {
        throw std::runtime_error("conv2d_forward: X is smaller than N*C_in*H*W");
    }
    if (tensor_numel(Wt) != need_w) {
        throw std::runtime_error("conv2d_forward: Wt must have C_out*(C_in/groups)*kH*kW elements");
    }
    if (bias && tensor_numel(*bias) != C_out) {
        throw std::runtime_error("conv2d_forward: bias must have C_out elements");
    }
    const int out_cols = static_cast<int>(out_cols_64);
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != X.dtype) {
        Y.resize(N, out_cols, X.dtype);
    }
    if (N == 0 || out_cols == 0) return;

    const float* Xp = X.host_f32();
    const float* Wp = Wt.host_f32();
    const float* Bp = bias ? bias->host_f32() : nullptr;
    float* Yp = Y.host_f32_mut();

    // Interior region: the output rows/cols for which every kernel tap is
    // guaranteed in-bounds (the whole kH*kW*dil window sits inside the padded
    // input), computed once — independent of n/oc. In-bounds is monotonic in
    // (oh, ow), so the intersection across all kh (resp. kw) is itself a
    // single contiguous range. Only the thin border ring outside that range
    // needs the per-tap bounds check; the interior runs a branch-free loop.
    std::int64_t oh_lo_64 = (static_cast<std::int64_t>(pad_h) + stride_h - 1) / stride_h;
    std::int64_t oh_hi_64 = static_cast<std::int64_t>(H) - 1 + pad_h - static_cast<std::int64_t>(kH - 1) * dil_h;
    oh_hi_64 = (oh_hi_64 >= 0) ? (oh_hi_64 / stride_h) : -1;
    if (oh_lo_64 < 0) oh_lo_64 = 0;
    if (oh_hi_64 >= H_out) oh_hi_64 = H_out - 1;
    const int oh_lo = static_cast<int>(std::min<std::int64_t>(oh_lo_64, H_out));
    const int oh_hi = static_cast<int>(oh_hi_64);

    std::int64_t ow_lo_64 = (static_cast<std::int64_t>(pad_w) + stride_w - 1) / stride_w;
    std::int64_t ow_hi_64 = static_cast<std::int64_t>(W) - 1 + pad_w - static_cast<std::int64_t>(kW - 1) * dil_w;
    ow_hi_64 = (ow_hi_64 >= 0) ? (ow_hi_64 / stride_w) : -1;
    if (ow_lo_64 < 0) ow_lo_64 = 0;
    if (ow_hi_64 >= W_out) ow_hi_64 = W_out - 1;
    const int ow_lo = static_cast<int>(std::min<std::int64_t>(ow_lo_64, W_out));
    const int ow_hi = static_cast<int>(ow_hi_64);

    const bool has_interior = (oh_lo <= oh_hi) && (ow_lo <= ow_hi);

    // Each n exclusively owns Y's batch slice n (X/Wt/bias are read-only), so
    // this parallelizes across n with no cross-thread writes.
    parallel_for(static_cast<std::size_t>(N), [&](std::size_t ni) {
        const std::size_t n = ni;
        const std::size_t hw = static_cast<std::size_t>(H) * static_cast<std::size_t>(W);
        const std::size_t k_spatial = static_cast<std::size_t>(kH) * static_cast<std::size_t>(kW);
        for (int oc = 0; oc < C_out; ++oc) {
            const int g = oc / Cg_out;
            const int ic_base = g * Cg_in;
            const std::size_t w_oc_base = static_cast<std::size_t>(oc) * static_cast<std::size_t>(Cg_in) * k_spatial;
            const float bias_v = Bp ? Bp[oc] : 0.0f;

            // Border pixel: same bounds-checked accumulation as before.
            auto compute_bordered = [&](int oh, int ow) -> float {
                const std::int64_t in_h_origin = static_cast<std::int64_t>(oh) * stride_h - pad_h;
                const std::int64_t in_w_origin = static_cast<std::int64_t>(ow) * stride_w - pad_w;
                float acc = 0.0f;
                for (int ic_local = 0; ic_local < Cg_in; ++ic_local) {
                    const int ic = ic_base + ic_local;
                    const std::size_t w_ic_base = w_oc_base + static_cast<std::size_t>(ic_local) * k_spatial;
                    const std::size_t x_ic_base = (n * static_cast<std::size_t>(C_in) + static_cast<std::size_t>(ic)) * hw;
                    for (int kh = 0; kh < kH; ++kh) {
                        const std::int64_t in_h = in_h_origin + static_cast<std::int64_t>(kh) * dil_h;
                        if (in_h < 0 || in_h >= H) continue;
                        const std::size_t x_row_base = x_ic_base + static_cast<std::size_t>(in_h) * static_cast<std::size_t>(W);
                        const std::size_t w_row_base = w_ic_base + static_cast<std::size_t>(kh) * static_cast<std::size_t>(kW);
                        for (int kw = 0; kw < kW; ++kw) {
                            const std::int64_t in_w = in_w_origin + static_cast<std::int64_t>(kw) * dil_w;
                            if (in_w < 0 || in_w >= W) continue;
                            acc += Xp[x_row_base + static_cast<std::size_t>(in_w)] *
                                   Wp[w_row_base + static_cast<std::size_t>(kw)];
                        }
                    }
                }
                return acc;
            };

            // Interior pixel: every tap is guaranteed in-bounds — no checks.
            auto compute_interior = [&](int oh, int ow) -> float {
                const std::int64_t in_h_origin = static_cast<std::int64_t>(oh) * stride_h - pad_h;
                const std::int64_t in_w_origin = static_cast<std::int64_t>(ow) * stride_w - pad_w;
                float acc = 0.0f;
                for (int ic_local = 0; ic_local < Cg_in; ++ic_local) {
                    const int ic = ic_base + ic_local;
                    const std::size_t w_ic_base = w_oc_base + static_cast<std::size_t>(ic_local) * k_spatial;
                    const std::size_t x_ic_base = (n * static_cast<std::size_t>(C_in) + static_cast<std::size_t>(ic)) * hw;
                    for (int kh = 0; kh < kH; ++kh) {
                        const std::int64_t in_h = in_h_origin + static_cast<std::int64_t>(kh) * dil_h;
                        const std::size_t x_row_base = x_ic_base + static_cast<std::size_t>(in_h) * static_cast<std::size_t>(W);
                        const std::size_t w_row_base = w_ic_base + static_cast<std::size_t>(kh) * static_cast<std::size_t>(kW);
                        for (int kw = 0; kw < kW; ++kw) {
                            const std::int64_t in_w = in_w_origin + static_cast<std::int64_t>(kw) * dil_w;
                            acc += Xp[x_row_base + static_cast<std::size_t>(in_w)] *
                                   Wp[w_row_base + static_cast<std::size_t>(kw)];
                        }
                    }
                }
                return acc;
            };

            for (int oh = 0; oh < H_out; ++oh) {
                const std::size_t y_row_base =
                    ((n * static_cast<std::size_t>(C_out) + static_cast<std::size_t>(oc)) *
                         static_cast<std::size_t>(H_out) +
                     static_cast<std::size_t>(oh)) *
                    static_cast<std::size_t>(W_out);
                const bool oh_interior = has_interior && oh >= oh_lo && oh <= oh_hi;
                if (!oh_interior) {
                    for (int ow = 0; ow < W_out; ++ow) {
                        Yp[y_row_base + ow] = compute_bordered(oh, ow) + bias_v;
                    }
                    continue;
                }
                for (int ow = 0; ow < ow_lo; ++ow) {
                    Yp[y_row_base + ow] = compute_bordered(oh, ow) + bias_v;
                }
                for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                    Yp[y_row_base + ow] = compute_interior(oh, ow) + bias_v;
                }
                for (int ow = ow_hi + 1; ow < W_out; ++ow) {
                    Yp[y_row_base + ow] = compute_bordered(oh, ow) + bias_v;
                }
            }
        }
    });
}

void conv2d_backward_input(const ::brotensor::Tensor& Wt,
                           const ::brotensor::Tensor& dY,
                           int N, int C_in, int H, int W,
                           int C_out, int kH, int kW,
                           int stride_h, int stride_w,
                           int pad_h, int pad_w,
                           int dil_h, int dil_w,
                           int groups,
                           ::brotensor::Tensor& dX) {
    if (dY.dtype != Wt.dtype) {
        throw std::runtime_error("conv2d_backward_input: dY dtype must match Wt");
    }
    check_groups("conv2d_backward_input", C_in, C_out, groups);
    check_conv_params("conv2d_backward_input", N, H, W, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    const int Cg_in  = C_in  / groups;
    const int Cg_out = C_out / groups;
    const int H_out = out_dim("conv2d_backward_input", H, pad_h, dil_h, kH, stride_h);
    const int W_out = out_dim("conv2d_backward_input", W, pad_w, dil_w, kW, stride_w);
    const std::int64_t need_w = checked_prod("conv2d_backward_input", {C_out, Cg_in, kH, kW});
    const std::int64_t need_dy = checked_prod("conv2d_backward_input", {N, C_out, H_out, W_out});
    const std::int64_t in_cols_64 = checked_prod("conv2d_backward_input", {C_in, H, W});
    if (in_cols_64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("conv2d_backward_input: input columns overflow int");
    }
    (void)checked_prod("conv2d_backward_input", {N, in_cols_64});
    if (tensor_numel(Wt) != need_w) {
        throw std::runtime_error("conv2d_backward_input: Wt shape mismatch");
    }
    if (tensor_numel(dY) < need_dy) {
        throw std::runtime_error("conv2d_backward_input: dY is smaller than N*C_out*H_out*W_out");
    }
    const int in_cols = static_cast<int>(in_cols_64);
    if (dX.rows != N || dX.cols != in_cols || dX.dtype != Wt.dtype) {
        dX.resize(N, in_cols, Wt.dtype);
    }
    if (N == 0 || in_cols == 0) return;

    const float* Wp  = Wt.host_f32();
    const float* dYp = dY.host_f32();
    float* dXp = dX.host_f32_mut();

    // Gather form: one accumulation per input pixel, inverting the forward
    // index relation in_h = stride_h*i_out - pad_h + dil_h*kh.
    // Each n exclusively owns dX's batch slice n (dY/Wt are read-only), so
    // this parallelizes across n with no cross-thread writes.
    parallel_for(static_cast<std::size_t>(N), [&](std::size_t ni) {
        const int n = static_cast<int>(ni);
        for (int c_in = 0; c_in < C_in; ++c_in) {
            const int g = c_in / Cg_in;
            const int c_in_local = c_in - g * Cg_in;
            const int oc_lo = g * Cg_out;
            const int oc_hi = oc_lo + Cg_out;
            for (int i = 0; i < H; ++i) {
                for (int j = 0; j < W; ++j) {
                    float acc = 0.0f;
                    for (int kh = 0; kh < kH; ++kh) {
                        const std::int64_t num_h = static_cast<std::int64_t>(i) + pad_h - static_cast<std::int64_t>(dil_h) * kh;
                        if (num_h < 0 || num_h % stride_h != 0) continue;
                        const std::int64_t i_out = num_h / stride_h;
                        if (i_out < 0 || i_out >= H_out) continue;
                        for (int kw = 0; kw < kW; ++kw) {
                            const std::int64_t num_w = static_cast<std::int64_t>(j) + pad_w - static_cast<std::int64_t>(dil_w) * kw;
                            if (num_w < 0 || num_w % stride_w != 0) continue;
                            const std::int64_t j_out = num_w / stride_w;
                            if (j_out < 0 || j_out >= W_out) continue;
                            for (int c_out = oc_lo; c_out < oc_hi; ++c_out) {
                                const std::size_t dy_idx =
                                    ((static_cast<std::size_t>(n) * static_cast<std::size_t>(C_out) +
                                      static_cast<std::size_t>(c_out)) *
                                         static_cast<std::size_t>(H_out) +
                                     static_cast<std::size_t>(i_out)) *
                                        static_cast<std::size_t>(W_out) +
                                    static_cast<std::size_t>(j_out);
                                const std::size_t w_idx =
                                    ((static_cast<std::size_t>(c_out) * static_cast<std::size_t>(Cg_in) +
                                      static_cast<std::size_t>(c_in_local)) *
                                         static_cast<std::size_t>(kH) +
                                     static_cast<std::size_t>(kh)) *
                                        static_cast<std::size_t>(kW) +
                                    static_cast<std::size_t>(kw);
                                acc += dYp[dy_idx] * Wp[w_idx];
                            }
                        }
                    }
                    const std::size_t dx_idx =
                        ((static_cast<std::size_t>(n) * static_cast<std::size_t>(C_in) +
                          static_cast<std::size_t>(c_in)) *
                             static_cast<std::size_t>(H) +
                         static_cast<std::size_t>(i)) *
                            static_cast<std::size_t>(W) +
                        static_cast<std::size_t>(j);
                    dXp[dx_idx] = acc;   // overwrite
                }
            }
        }
    });
}

void conv2d_backward_weight(const ::brotensor::Tensor& X,
                            const ::brotensor::Tensor& dY,
                            int N, int C_in, int H, int W,
                            int C_out, int kH, int kW,
                            int stride_h, int stride_w,
                            int pad_h, int pad_w,
                            int dil_h, int dil_w,
                            int groups,
                            ::brotensor::Tensor& dWt) {
    if (dY.dtype != X.dtype || dWt.dtype != X.dtype) {
        throw std::runtime_error(
            "conv2d_backward_weight: X, dY, dWt dtype must match");
    }
    check_groups("conv2d_backward_weight", C_in, C_out, groups);
    check_conv_params("conv2d_backward_weight", N, H, W, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    const int Cg_in  = C_in  / groups;
    const int Cg_out = C_out / groups;
    const int H_out = out_dim("conv2d_backward_weight", H, pad_h, dil_h, kH, stride_h);
    const int W_out = out_dim("conv2d_backward_weight", W, pad_w, dil_w, kW, stride_w);
    const std::int64_t w_cols = checked_prod("conv2d_backward_weight", {Cg_in, kH, kW});
    const std::int64_t total = checked_prod("conv2d_backward_weight", {C_out, w_cols});
    const std::int64_t need_x = checked_prod("conv2d_backward_weight", {N, C_in, H, W});
    const std::int64_t need_dy = checked_prod("conv2d_backward_weight", {N, C_out, H_out, W_out});
    if (dWt.rows != C_out || static_cast<std::int64_t>(dWt.cols) != w_cols) {
        throw std::runtime_error("conv2d_backward_weight: dWt shape mismatch");
    }
    if (tensor_numel(X) < need_x) {
        throw std::runtime_error("conv2d_backward_weight: X is smaller than N*C_in*H*W");
    }
    if (tensor_numel(dY) < need_dy) {
        throw std::runtime_error("conv2d_backward_weight: dY is smaller than N*C_out*H_out*W_out");
    }
    if (total == 0 || N == 0) return;

    const float* Xp  = X.host_f32();
    const float* dYp = dY.host_f32();
    float* dWp = dWt.host_f32_mut();

    // One accumulation per weight element; accumulate (+=) into dWt to match
    // the GPU's FP32-scratch-fold-into-dWt contract.
    //
    // NOT parallelized over n: here n is the innermost reduction axis (every
    // batch item's contribution sums into the same dWp[w_idx]), not the outer
    // axis — naively wrapping parallel_for around n would have every thread
    // racing on the same dWt elements. Parallelizing over c_out instead would
    // be race-free (each c_out row of dWt is disjoint), but that's a
    // different axis than what this task scopes to, so left single-threaded.
    for (int c_out = 0; c_out < C_out; ++c_out) {
        const int g = c_out / Cg_out;
        for (int c_in_local = 0; c_in_local < Cg_in; ++c_in_local) {
            const int c_in = g * Cg_in + c_in_local;
            for (int kh = 0; kh < kH; ++kh) {
                for (int kw = 0; kw < kW; ++kw) {
                    float acc = 0.0f;
                    for (int n = 0; n < N; ++n) {
                        for (int i_out = 0; i_out < H_out; ++i_out) {
                            const std::int64_t in_h =
                                static_cast<std::int64_t>(i_out) * stride_h - pad_h + static_cast<std::int64_t>(kh) * dil_h;
                            if (in_h < 0 || in_h >= H) continue;
                            for (int j_out = 0; j_out < W_out; ++j_out) {
                                const std::int64_t in_w =
                                    static_cast<std::int64_t>(j_out) * stride_w - pad_w + static_cast<std::int64_t>(kw) * dil_w;
                                if (in_w < 0 || in_w >= W) continue;
                                const std::size_t x_idx =
                                    ((static_cast<std::size_t>(n) * static_cast<std::size_t>(C_in) +
                                      static_cast<std::size_t>(c_in)) *
                                         static_cast<std::size_t>(H) +
                                     static_cast<std::size_t>(in_h)) *
                                        static_cast<std::size_t>(W) +
                                    static_cast<std::size_t>(in_w);
                                const std::size_t dy_idx =
                                    ((static_cast<std::size_t>(n) * static_cast<std::size_t>(C_out) +
                                      static_cast<std::size_t>(c_out)) *
                                         static_cast<std::size_t>(H_out) +
                                     static_cast<std::size_t>(i_out)) *
                                        static_cast<std::size_t>(W_out) +
                                    static_cast<std::size_t>(j_out);
                                acc += dYp[dy_idx] * Xp[x_idx];
                            }
                        }
                    }
                    const std::size_t w_idx =
                        ((static_cast<std::size_t>(c_out) * static_cast<std::size_t>(Cg_in) +
                          static_cast<std::size_t>(c_in_local)) *
                             static_cast<std::size_t>(kH) +
                         static_cast<std::size_t>(kh)) *
                            static_cast<std::size_t>(kW) +
                        static_cast<std::size_t>(kw);
                    dWp[w_idx] += acc;   // accumulate
                }
            }
        }
    }
}

void conv2d_backward_bias(const ::brotensor::Tensor& dY,
                          int N, int C_out, int H_out, int W_out,
                          ::brotensor::Tensor& dB) {
    if (dB.dtype != dY.dtype) {
        throw std::runtime_error("conv2d_backward_bias: dB dtype must match dY");
    }
    if (N < 0 || C_out < 0 || H_out < 0 || W_out < 0) {
        throw std::runtime_error("conv2d_backward_bias: negative dimension");
    }
    const std::int64_t need_dy = checked_prod("conv2d_backward_bias", {N, C_out, H_out, W_out});
    if (tensor_numel(dY) < need_dy) {
        throw std::runtime_error("conv2d_backward_bias: dY is smaller than N*C_out*H_out*W_out");
    }
    if (dB.rows != C_out || dB.cols != 1) {
        throw std::runtime_error("conv2d_backward_bias: dB shape mismatch");
    }
    if (C_out == 0 || N == 0 || H_out == 0 || W_out == 0) return;

    const float* dYp = dY.host_f32();
    float* dBp = dB.host_f32_mut();

    const std::size_t spatial = static_cast<std::size_t>(H_out) * static_cast<std::size_t>(W_out);
    // Per-channel sum over (N, H_out, W_out); accumulate (+=) into dB to match
    // the GPU's FP32-scratch-fold-into-dB contract.
    //
    // NOT parallelized over n: n is the reduction axis here too (summed into
    // the same dBp[c_out] for every batch item), so it's left single-threaded
    // for the same reason as conv2d_backward_weight above.
    for (int c_out = 0; c_out < C_out; ++c_out) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            const std::size_t base =
                (static_cast<std::size_t>(n) * static_cast<std::size_t>(C_out) +
                 static_cast<std::size_t>(c_out)) * spatial;
            for (std::size_t sp = 0; sp < spatial; ++sp) {
                acc += dYp[base + sp];
            }
        }
        dBp[c_out] += acc;   // accumulate
    }
}

} // namespace brotensor::detail::cpu
