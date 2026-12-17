// CPU reference implementations for extended math, reductions, N-D permute,
// 3D causal video VAE ops, and unified GGUF Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K ops.

#include <brotensor/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::detail::cpu {

void dequant_q4k_to_fp16(const ::brotensor::Tensor& W_q4k, ::brotensor::Tensor& W_fp16);
void dequant_q8_0_to_fp16(const ::brotensor::Tensor& W_q8, ::brotensor::Tensor& W_fp16);
void dequant_q6k_to_fp16(const ::brotensor::Tensor& W_q6k, ::brotensor::Tensor& W_fp16);

namespace {

[[noreturn]] void fail(const char* op, const std::string& msg) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + msg);
}

int pad_src_idx(int rel, int len, int mode) {
    if (rel >= 0 && rel < len) return rel;
    if (mode == 0) return -1;
    if (mode == 2) return rel < 0 ? 0 : (len - 1);
    if (len <= 1) return 0;
    const int period = 2 * (len - 1);
    int q = rel % period;
    if (q < 0) q += period;
    return q < len ? q : (period - q);
}

inline uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

}  // namespace

void sub_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x) {
    if (y.dtype != x.dtype || y.size() != x.size()) fail("sub_inplace", "shape/dtype mismatch");
    const int n = y.size();
    float* yp = y.host_f32_mut();
    const float* xp = x.host_f32();
    for (int i = 0; i < n; ++i) yp[i] -= xp[i];
}

void max_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x) {
    if (y.dtype != x.dtype || y.size() != x.size()) fail("max_inplace", "shape/dtype mismatch");
    const int n = y.size();
    float* yp = y.host_f32_mut();
    const float* xp = x.host_f32();
    for (int i = 0; i < n; ++i) yp[i] = std::max(yp[i], xp[i]);
}

void min_inplace(::brotensor::Tensor& y, const ::brotensor::Tensor& x) {
    if (y.dtype != x.dtype || y.size() != x.size()) fail("min_inplace", "shape/dtype mismatch");
    const int n = y.size();
    float* yp = y.host_f32_mut();
    const float* xp = x.host_f32();
    for (int i = 0; i < n; ++i) yp[i] = std::min(yp[i], xp[i]);
}

void sqrt_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y) {
    if (&x != &y && (y.rows != x.rows || y.cols != x.cols || y.dtype != x.dtype)) y.resize(x.rows, x.cols, x.dtype);
    const int n = x.size();
    const float* xp = x.host_f32();
    float* yp = y.host_f32_mut();
    for (int i = 0; i < n; ++i) yp[i] = std::sqrt(xp[i]);
}

void abs_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y) {
    if (&x != &y && (y.rows != x.rows || y.cols != x.cols || y.dtype != x.dtype)) y.resize(x.rows, x.cols, x.dtype);
    const int n = x.size();
    const float* xp = x.host_f32();
    float* yp = y.host_f32_mut();
    for (int i = 0; i < n; ++i) yp[i] = std::fabs(xp[i]);
}

void neg_forward(const ::brotensor::Tensor& x, ::brotensor::Tensor& y) {
    if (&x != &y && (y.rows != x.rows || y.cols != x.cols || y.dtype != x.dtype)) y.resize(x.rows, x.cols, x.dtype);
    const int n = x.size();
    const float* xp = x.host_f32();
    float* yp = y.host_f32_mut();
    for (int i = 0; i < n; ++i) yp[i] = -xp[i];
}

void pow_scalar_forward(const ::brotensor::Tensor& x, float exponent, ::brotensor::Tensor& y) {
    if (&x != &y && (y.rows != x.rows || y.cols != x.cols || y.dtype != x.dtype)) y.resize(x.rows, x.cols, x.dtype);
    const int n = x.size();
    const float* xp = x.host_f32();
    float* yp = y.host_f32_mut();
    for (int i = 0; i < n; ++i) {
        const float av = std::fabs(xp[i]);
        yp[i] = (av > 0.0f) ? std::pow(av, exponent) : (exponent == 0.0f ? 1.0f : 0.0f);
    }
}

void broadcast_binary(const ::brotensor::Tensor& A, const ::brotensor::Tensor& B, int op, ::brotensor::Tensor& Y) {
    if (A.dtype != Dtype::FP32 || B.dtype != Dtype::FP32) fail("broadcast_binary", "FP32 only on CPU");
    if (op < 0 || op > 3) fail("broadcast_binary", "op must be 0..3");
    int mode = -1;
    if (B.rows == A.rows && B.cols == A.cols) mode = 3;
    else if (B.rows == 1 && B.cols == A.cols) mode = 0;
    else if (B.rows == A.rows && B.cols == 1) mode = 1;
    else if (B.rows == 1 && B.cols == 1) mode = 2;
    else fail("broadcast_binary", "B shape must match (R,C), (1,C), (R,1), or (1,1)");
    if (Y.rows != A.rows || Y.cols != A.cols || Y.dtype != A.dtype) Y.resize(A.rows, A.cols, A.dtype);
    const float* ap = A.host_f32();
    const float* bp = B.host_f32();
    float* yp = Y.host_f32_mut();
    for (int r = 0; r < A.rows; ++r) {
        for (int c = 0; c < A.cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * A.cols + c;
            const float bv = mode == 3 ? bp[idx] : (mode == 0 ? bp[c] : (mode == 1 ? bp[r] : bp[0]));
            const float av = ap[idx];
            yp[idx] = op == 0 ? (av + bv) : (op == 1 ? (av - bv) : (op == 2 ? (av * bv) : (av / bv)));
        }
    }
}

void where_forward(const ::brotensor::Tensor& Cond, const ::brotensor::Tensor& A,
                   const ::brotensor::Tensor& B, ::brotensor::Tensor& Y) {
    if (Cond.dtype != Dtype::FP32 || A.dtype != Dtype::FP32 || B.dtype != Dtype::FP32) {
        fail("where_forward", "FP32 only on CPU");
    }
    if (Cond.size() != A.size() || B.size() != A.size()) fail("where_forward", "shape mismatch");
    if (Y.rows != A.rows || Y.cols != A.cols || Y.dtype != A.dtype) Y.resize(A.rows, A.cols, A.dtype);
    const int n = A.size();
    const float* cp = Cond.host_f32();
    const float* ap = A.host_f32();
    const float* bp = B.host_f32();
    float* yp = Y.host_f32_mut();
    for (int i = 0; i < n; ++i) yp[i] = (cp[i] != 0.0f) ? ap[i] : bp[i];
}

void mean_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y) {
    if (Y.rows != X.rows || Y.cols != 1 || Y.dtype != X.dtype) Y.resize(X.rows, 1, X.dtype);
    if (X.rows == 0) return;
    if (X.cols == 0) { Y.zero(); return; }
    const float* xp = X.host_f32();
    float* yp = Y.host_f32_mut();
    const float inv = 1.0f / static_cast<float>(X.cols);
    for (int r = 0; r < X.rows; ++r) {
        float s = 0.0f;
        const float* row = xp + static_cast<std::size_t>(r) * X.cols;
        for (int c = 0; c < X.cols; ++c) s += row[c];
        yp[r] = s * inv;
    }
}

void mean_cols(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y) {
    if (Y.rows != 1 || Y.cols != X.cols || Y.dtype != X.dtype) Y.resize(1, X.cols, X.dtype);
    if (X.cols == 0) return;
    if (X.rows == 0) { Y.zero(); return; }
    const float* xp = X.host_f32();
    float* yp = Y.host_f32_mut();
    const float inv = 1.0f / static_cast<float>(X.rows);
    for (int c = 0; c < X.cols; ++c) {
        float s = 0.0f;
        for (int r = 0; r < X.rows; ++r) s += xp[static_cast<std::size_t>(r) * X.cols + c];
        yp[c] = s * inv;
    }
}

void max_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y) {
    if (Y.rows != X.rows || Y.cols != 1 || Y.dtype != X.dtype) Y.resize(X.rows, 1, X.dtype);
    if (X.rows == 0) return;
    if (X.cols == 0) { Y.zero(); return; }
    const float* xp = X.host_f32();
    float* yp = Y.host_f32_mut();
    for (int r = 0; r < X.rows; ++r) {
        const float* row = xp + static_cast<std::size_t>(r) * X.cols;
        float m = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < X.cols; ++c) m = std::max(m, row[c]);
        yp[r] = m;
    }
}

void min_rows(const ::brotensor::Tensor& X, ::brotensor::Tensor& Y) {
    if (Y.rows != X.rows || Y.cols != 1 || Y.dtype != X.dtype) Y.resize(X.rows, 1, X.dtype);
    if (X.rows == 0) return;
    if (X.cols == 0) { Y.zero(); return; }
    const float* xp = X.host_f32();
    float* yp = Y.host_f32_mut();
    for (int r = 0; r < X.rows; ++r) {
        const float* row = xp + static_cast<std::size_t>(r) * X.cols;
        float m = std::numeric_limits<float>::infinity();
        for (int c = 0; c < X.cols; ++c) m = std::min(m, row[c]);
        yp[r] = m;
    }
}

void permute_forward(const ::brotensor::Tensor& X, const int* dims, const int* perm, int ndim, ::brotensor::Tensor& Y) {
    constexpr const char* op = "permute_forward";
    if (ndim < 1 || ndim > 5 || !dims || !perm) fail(op, "ndim must be in [1, 5]");
    int d5[5] = {1, 1, 1, 1, 1};
    int p5[5] = {0, 1, 2, 3, 4};
    bool seen[5] = {};
    const int lead = 5 - ndim;
    long long total = 1;
    for (int i = 0; i < ndim; ++i) {
        if (dims[i] < 0 || perm[i] < 0 || perm[i] >= ndim || seen[perm[i]]) fail(op, "invalid dims/perm");
        seen[perm[i]] = true;
        d5[lead + i] = dims[i];
        p5[lead + i] = lead + perm[i];
        total *= dims[i];
    }
    if (total != X.size()) fail(op, "product of dims must equal X.size()");
    int in_stride[5] = {};
    in_stride[4] = 1;
    for (int i = 3; i >= 0; --i) in_stride[i] = in_stride[i + 1] * d5[i + 1];
    int out_d[5] = {}, s_perm[5] = {};
    for (int i = 0; i < 5; ++i) {
        out_d[i] = d5[p5[i]];
        s_perm[i] = in_stride[p5[i]];
    }
    const int out_rows = (ndim == 1) ? 1 : out_d[lead];
    const int out_cols = out_rows > 0 ? static_cast<int>(total / out_rows) : 0;
    if (Y.rows != out_rows || Y.cols != out_cols || Y.dtype != X.dtype) Y.resize(out_rows, out_cols, X.dtype);
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(X.dtype));
    const auto* src = static_cast<const uint8_t*>(X.data);
    auto* dst = static_cast<uint8_t*>(Y.data);
    std::size_t pos = 0;
    for (int i0 = 0; i0 < out_d[0]; ++i0)
        for (int i1 = 0; i1 < out_d[1]; ++i1)
            for (int i2 = 0; i2 < out_d[2]; ++i2)
                for (int i3 = 0; i3 < out_d[3]; ++i3)
                    for (int i4 = 0; i4 < out_d[4]; ++i4, ++pos) {
                        const std::size_t si = static_cast<std::size_t>(
                            i0 * s_perm[0] + i1 * s_perm[1] + i2 * s_perm[2] + i3 * s_perm[3] + i4 * s_perm[4]);
                        std::memcpy(dst + pos * es, src + si * es, es);
                    }
}

void pad3d_forward(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                   int pt0, int pt1, int ph0, int ph1, int pw0, int pw1, int mode, ::brotensor::Tensor& Y) {
    constexpr const char* op = "pad3d_forward";
    if (N < 0 || C < 0 || T < 0 || H < 0 || W < 0 || mode < 0 || mode > 2) fail(op, "invalid args");
    const int To = T + pt0 + pt1, Ho = H + ph0 + ph1, Wo = W + pw0 + pw1;
    const int out_cols = C * To * Ho * Wo;
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != X.dtype) Y.resize(N, out_cols, X.dtype);
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(X.dtype));
    const auto* src = static_cast<const uint8_t*>(X.data);
    auto* dst = static_cast<uint8_t*>(Y.data);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
            for (int ot = 0; ot < To; ++ot) {
                const int st = pad_src_idx(ot - pt0, T, mode);
                for (int oh = 0; oh < Ho; ++oh) {
                    const int sh = pad_src_idx(oh - ph0, H, mode);
                    for (int ow = 0; ow < Wo; ++ow) {
                        const int sw = pad_src_idx(ow - pw0, W, mode);
                        const std::size_t oi = ((((std::size_t)n * C + c) * To + ot) * Ho + oh) * Wo + ow;
                        if (st < 0 || sh < 0 || sw < 0) {
                            std::memset(dst + oi * es, 0, es);
                        } else {
                            const std::size_t ii = ((((std::size_t)n * C + c) * T + st) * H + sh) * W + sw;
                            std::memcpy(dst + oi * es, src + ii * es, es);
                        }
                    }
                }
            }
}

void upsample_nearest_3d(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                         int st, int sh, int sw, ::brotensor::Tensor& Y) {
    const int To = T * st, Ho = H * sh, Wo = W * sw;
    const int out_cols = C * To * Ho * Wo;
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != X.dtype) Y.resize(N, out_cols, X.dtype);
    const std::size_t es = static_cast<std::size_t>(dtype_size_bytes(X.dtype));
    const auto* src = static_cast<const uint8_t*>(X.data);
    auto* dst = static_cast<uint8_t*>(Y.data);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
            for (int ot = 0; ot < To; ++ot)
                for (int oh = 0; oh < Ho; ++oh)
                    for (int ow = 0; ow < Wo; ++ow) {
                        const std::size_t oi = ((((std::size_t)n * C + c) * To + ot) * Ho + oh) * Wo + ow;
                        const std::size_t ii = ((((std::size_t)n * C + c) * T + (ot / st)) * H + (oh / sh)) * W + (ow / sw);
                        std::memcpy(dst + oi * es, src + ii * es, es);
                    }
}

void downsample_avg_3d(const ::brotensor::Tensor& X, int N, int C, int T, int H, int W,
                       int st, int sh, int sw, ::brotensor::Tensor& Y) {
    if (T % st != 0 || H % sh != 0 || W % sw != 0) fail("downsample_avg_3d", "strides must divide dims");
    const int To = T / st, Ho = H / sh, Wo = W / sw;
    const int out_cols = C * To * Ho * Wo;
    if (Y.rows != N || Y.cols != out_cols || Y.dtype != X.dtype) Y.resize(N, out_cols, X.dtype);
    const float* xp = X.host_f32();
    float* yp = Y.host_f32_mut();
    const float inv = 1.0f / static_cast<float>(st * sh * sw);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
            for (int ot = 0; ot < To; ++ot)
                for (int oh = 0; oh < Ho; ++oh)
                    for (int ow = 0; ow < Wo; ++ow) {
                        float s = 0.0f;
                        for (int dt = 0; dt < st; ++dt)
                            for (int dh = 0; dh < sh; ++dh)
                                for (int dw = 0; dw < sw; ++dw) {
                                    const std::size_t ii =
                                        ((((std::size_t)n * C + c) * T + (ot * st + dt)) * H + (oh * sh + dh)) * W +
                                        (ow * sw + dw);
                                    s += xp[ii];
                                }
                        const std::size_t oi = ((((std::size_t)n * C + c) * To + ot) * Ho + oh) * Wo + ow;
                        yp[oi] = s * inv;
                    }
}

void dequant_gguf_to_fp16(const ::brotensor::Tensor& Wq, ::brotensor::Tensor& W_fp16) {
    if (Wq.dtype == Dtype::Q4_K) { dequant_q4k_to_fp16(Wq, W_fp16); return; }
    if (Wq.dtype == Dtype::Q8_0) { dequant_q8_0_to_fp16(Wq, W_fp16); return; }
    if (Wq.dtype == Dtype::Q6_K) { dequant_q6k_to_fp16(Wq, W_fp16); return; }

    const int rows = Wq.rows, cols = Wq.cols;
    if (W_fp16.rows != rows || W_fp16.cols != cols || W_fp16.dtype != Dtype::FP16) {
        W_fp16.resize(rows, cols, Dtype::FP16);
    }
    const auto* src = static_cast<const uint8_t*>(Wq.data);
    uint16_t* dst = W_fp16.host_fp16_mut();

    if (Wq.dtype == Dtype::Q4_0) {
        const int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (static_cast<std::size_t>(r) * nb + b) * 18;
                const float d = fp16_bits_to_fp32(read_u16(blk));
                uint16_t* out = dst + static_cast<std::size_t>(r) * cols + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blk[2 + j];
                    out[j]      = fp32_to_fp16_bits((static_cast<float>(byte & 0x0fu) - 8.0f) * d);
                    out[j + 16] = fp32_to_fp16_bits((static_cast<float>(byte >> 4) - 8.0f) * d);
                }
            }
        }
    } else if (Wq.dtype == Dtype::Q5_0) {
        const int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (static_cast<std::size_t>(r) * nb + b) * 22;
                const float d = fp16_bits_to_fp32(read_u16(blk));
                const uint32_t qh = read_u32(blk + 2);
                uint16_t* out = dst + static_cast<std::size_t>(r) * cols + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blk[6 + j];
                    const int lo = (byte & 0x0f) | (((qh >> j) & 1u) << 4);
                    const int hi = (byte >> 4) | (((qh >> (j + 16)) & 1u) << 4);
                    out[j]      = fp32_to_fp16_bits((static_cast<float>(lo) - 16.0f) * d);
                    out[j + 16] = fp32_to_fp16_bits((static_cast<float>(hi) - 16.0f) * d);
                }
            }
        }
    } else if (Wq.dtype == Dtype::Q5_K) {
        const int nb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (static_cast<std::size_t>(r) * nb + b) * 176;
                const float d = fp16_bits_to_fp32(read_u16(blk));
                const float dmin = fp16_bits_to_fp32(read_u16(blk + 2));
                const uint8_t* sc_bytes = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                uint16_t* out = dst + static_cast<std::size_t>(r) * cols + b * 256;
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mn = 0;
                    if (j < 4) {
                        sc = sc_bytes[j] & 63;
                        mn = sc_bytes[j + 4] & 63;
                    } else {
                        sc = (sc_bytes[j + 4] & 0x0f) | ((sc_bytes[j - 4] >> 6) << 4);
                        mn = (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4);
                    }
                    const float ws = d * static_cast<float>(sc);
                    const float wm = dmin * static_cast<float>(mn);
                    const uint8_t* qptr = qs + (j / 2) * 32;
                    const int shift = (j & 1) * 4;
                    for (int l = 0; l < 32; ++l) {
                        const int q5 = ((qptr[l] >> shift) & 0x0f) | (((qh[l] >> j) & 1) << 4);
                        out[j * 32 + l] = fp32_to_fp16_bits(ws * static_cast<float>(q5) - wm);
                    }
                }
            }
        }
    } else {
        fail("dequant_gguf_to_fp16", "unsupported GGUF dtype");
    }
}

void linear_forward_batched_gguf_fp16(const ::brotensor::Tensor& Wq, const ::brotensor::Tensor* bias,
                                      const ::brotensor::Tensor& X_BD, ::brotensor::Tensor& Y_BD) {
    ::brotensor::Tensor W16;
    dequant_gguf_to_fp16(Wq, W16);
    const int B = X_BD.rows, K = X_BD.cols, N = Wq.rows;
    if (K != Wq.cols) fail("linear_forward_batched_gguf_fp16", "shape mismatch");
    if (Y_BD.rows != B || Y_BD.cols != N || Y_BD.dtype != X_BD.dtype) Y_BD.resize(B, N, X_BD.dtype);
    const uint16_t* w16 = W16.host_fp16();
    const bool x_f16 = (X_BD.dtype == Dtype::FP16);
    for (int m = 0; m < B; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            const uint16_t* wr = w16 + static_cast<std::size_t>(n) * K;
            for (int k = 0; k < K; ++k) {
                const float xv = x_f16 ? fp16_bits_to_fp32(X_BD.host_fp16()[static_cast<std::size_t>(m) * K + k])
                                       : X_BD.host_f32()[static_cast<std::size_t>(m) * K + k];
                acc += xv * fp16_bits_to_fp32(wr[k]);
            }
            if (bias && bias->size() > 0) {
                acc += x_f16 ? fp16_bits_to_fp32(bias->host_fp16()[n]) : bias->host_f32()[n];
            }
            const std::size_t oi = static_cast<std::size_t>(m) * N + n;
            if (x_f16) Y_BD.host_fp16_mut()[oi] = fp32_to_fp16_bits(acc);
            else Y_BD.host_f32_mut()[oi] = acc;
        }
    }
}

}  // namespace brotensor::detail::cpu
