// ─── CPU hyper-connection and mixture-of-experts ops (ops/moe.h) ──────────
//
// FP32 host references the GPU kernels are checked against; shapes are
// checked by the public wrappers (src/ops_moe.cpp). The expert linear
// dequantizes each pair's expert rows through the public dequant ops.

#include <brotensor/detail/dispatch.h>
#include <brotensor/ops/quant.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::detail::cpu {

namespace {

void fp32(const ::brotensor::Tensor& t, const char* op) {
    if (t.dtype != Dtype::FP32) throw std::runtime_error(std::string(op) + ": the CPU backend is FP32-only");
}

void out(::brotensor::Tensor& t, int rows, int cols) {
    if (t.rows != rows || t.cols != cols || t.dtype != Dtype::FP32) t.resize(rows, cols, Dtype::FP32);
}

float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void hyper_norm(const ::brotensor::Tensor& X, const ::brotensor::Tensor& gamma, int D, float eps, Dtype dt,
                ::brotensor::Tensor& Y) {
    fp32(X, "hyper_norm");
    if (dt != Dtype::FP32) throw std::runtime_error("hyper_norm: the CPU backend is FP32-only");
    out(Y, X.rows, X.cols);
    const float* x = X.host_f32();
    const float* g = gamma.host_f32();
    float* y = Y.host_f32_mut();
    const long long groups = static_cast<long long>(X.rows) * (X.cols / D);
    for (long long rg = 0; rg < groups; ++rg) {
        const float* xr = x + rg * D;
        double ss = 0.0;
        for (int j = 0; j < D; ++j) ss += static_cast<double>(xr[j]) * xr[j];
        const float rstd = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
        const float* gr = g + (rg % (X.cols / D)) * D;
        for (int j = 0; j < D; ++j) y[rg * D + j] = xr[j] * rstd * gr[j];
    }
}

void hyper_mix(const ::brotensor::Tensor& U, const ::brotensor::Tensor& Hn, int S, ::brotensor::Tensor& Y) {
    fp32(Hn, "hyper_mix");
    const int D = Hn.cols / S;
    out(Y, Hn.rows, D);
    const float* u = U.host_f32();
    const float* h = Hn.host_f32();
    float* y = Y.host_f32_mut();
    for (int r = 0; r < Hn.rows; ++r)
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                const long long i = static_cast<long long>(r) * Hn.cols + s * D + d;
                acc += sigm(u[i]) * h[i];
            }
            y[static_cast<long long>(r) * D + d] = acc / S;
        }
}

void hyper_inject(::brotensor::Tensor& H, const ::brotensor::Tensor& O, const ::brotensor::Tensor& W, int S) {
    fp32(H, "hyper_inject");
    fp32(O, "hyper_inject");
    fp32(W, "hyper_inject");
    const int D = O.cols;
    float* h = H.host_f32_mut();
    const float* o = O.host_f32();
    const float* w = W.host_f32();
    for (int r = 0; r < H.rows; ++r)
        for (int s = 0; s < S; ++s) {
            const float a = 2.0f * sigm(w[static_cast<long long>(r) * W.cols + s]);
            for (int d = 0; d < D; ++d) h[static_cast<long long>(r) * H.cols + s * D + d] += a * o[static_cast<long long>(r) * D + d];
        }
}

void ple_gate(const ::brotensor::Tensor& K, const ::brotensor::Tensor& Q, const ::brotensor::Tensor& V, int S,
              ::brotensor::Tensor& Y) {
    fp32(K, "ple_gate");
    fp32(V, "ple_gate");
    const int D = V.cols;
    out(Y, K.rows, K.cols);
    const float* k = K.host_f32();
    const float* q = Q.host_f32();
    const float* v = V.host_f32();
    float* y = Y.host_f32_mut();
    for (int r = 0; r < K.rows; ++r)
        for (int s = 0; s < S; ++s) {
            const long long base = static_cast<long long>(r) * K.cols + static_cast<long long>(s) * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(k[base + d]) * q[base + d];
            const float g = static_cast<float>(dot) / std::sqrt(static_cast<float>(D));
            const float m = std::sqrt(std::max(std::fabs(g), 1e-6f));
            const float gs = g > 0.0f ? m : (g < 0.0f ? -m : 0.0f);
            const float a = sigm(gs);
            for (int d = 0; d < D; ++d) y[base + d] = a * v[static_cast<long long>(r) * D + d];
        }
}

void moe_route(const ::brotensor::Tensor& L, int E, int k, bool normalize, ::brotensor::Tensor& Idx,
               ::brotensor::Tensor& Wt) {
    const bool shared = L.cols == E + 1;
    const int ko = k + (shared ? 1 : 0);
    if (Idx.rows != L.rows || Idx.cols != ko || Idx.dtype != Dtype::INT32) Idx.resize(L.rows, ko, Dtype::INT32);
    out(Wt, L.rows, ko);
    const float* l = L.host_f32();
    int32_t* idx = static_cast<int32_t*>(Idx.data);
    float* wt = Wt.host_f32_mut();
    std::vector<int> order(static_cast<std::size_t>(E));
    for (int r = 0; r < L.rows; ++r) {
        const float* lr = l + static_cast<long long>(r) * L.cols;
        for (int e = 0; e < E; ++e) order[static_cast<std::size_t>(e)] = e;
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
            const float va = lr[a], vb = lr[b];
            const bool na = std::isnan(va), nb = std::isnan(vb);
            if (na != nb) return !na;
            if (na) return a < b;
            return va > vb || (va == vb && a < b);
        });
        const float m = lr[order[0]];
        double all = 0.0, sel = 0.0;
        for (int e = 0; e < E; ++e) all += std::exp(static_cast<double>(lr[e] - m));
        for (int j = 0; j < k; ++j) sel += std::exp(static_cast<double>(lr[order[static_cast<std::size_t>(j)]] - m));
        const double den = normalize ? sel : all;
        for (int j = 0; j < k; ++j) {
            const int e = order[static_cast<std::size_t>(j)];
            idx[static_cast<long long>(r) * ko + j] = e;
            wt[static_cast<long long>(r) * ko + j] = static_cast<float>(std::exp(static_cast<double>(lr[e] - m)) / den);
        }
        if (shared) {
            idx[static_cast<long long>(r) * ko + k] = E;
            wt[static_cast<long long>(r) * ko + k] = sigm(lr[E]);
        }
    }
}

void moe_linear(const ::brotensor::Tensor& W, int experts, const ::brotensor::Tensor& Idx,
                const ::brotensor::Tensor& X, bool swiglu, ::brotensor::Tensor& Y) {
    fp32(X, "moe_linear");
    const int N = W.rows / experts, K = W.cols;
    const int pairs = Idx.rows * Idx.cols;
    const int S = Idx.cols;
    const int no = swiglu ? N / 2 : N;
    out(Y, pairs, no);
    const std::size_t rowbytes = static_cast<std::size_t>(K / dtype_block_size(W.dtype)) * dtype_block_bytes(W.dtype);
    const int32_t* idx = static_cast<const int32_t*>(Idx.data);
    const float* x = X.host_f32();
    float* y = Y.host_f32_mut();
    std::vector<float> w(static_cast<std::size_t>(N) * K);
    std::vector<float> acc(static_cast<std::size_t>(N));
    for (int p = 0; p < pairs; ++p) {
        const int e = idx[p];
        if (e < 0 || e >= experts) throw std::runtime_error("moe_linear: expert index out of range");
        const ::brotensor::Tensor We = ::brotensor::Tensor::view(
            W.device, static_cast<char*>(W.data) + static_cast<std::size_t>(e) * N * rowbytes, N, K, W.dtype);
        ::brotensor::Tensor w16;
        switch (W.dtype) {
            case Dtype::Q8_0: dequant_q8_0_to_fp16(We, w16); break;
            case Dtype::Q4_K: dequant_q4k_to_fp16(We, w16); break;
            case Dtype::Q6_K: dequant_q6k_to_fp16(We, w16); break;
            default: throw std::runtime_error("moe_linear: W must be Q8_0, Q4_K or Q6_K");
        }
        const uint16_t* wb = static_cast<const uint16_t*>(w16.data);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = fp16_bits_to_fp32(wb[i]);
        const float* xr = x + static_cast<long long>(X.rows == pairs ? p : p / S) * K;
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int j = 0; j < K; ++j) s += static_cast<double>(w[static_cast<std::size_t>(n) * K + j]) * xr[j];
            acc[static_cast<std::size_t>(n)] = static_cast<float>(s);
        }
        float* yr = y + static_cast<long long>(p) * no;
        for (int n = 0; n < no; ++n) {
            if (swiglu) {
                const float g = acc[static_cast<std::size_t>(n)], u = acc[static_cast<std::size_t>(n + no)];
                yr[n] = g * sigm(g) * u;
            } else {
                yr[n] = acc[static_cast<std::size_t>(n)];
            }
        }
    }
}

void moe_combine(const ::brotensor::Tensor& Y, const ::brotensor::Tensor& Wt, ::brotensor::Tensor& Out,
                 bool accumulate) {
    fp32(Y, "moe_combine");
    const int R = Wt.rows, S = Wt.cols, D = Y.cols;
    if (!accumulate) {
        out(Out, R, D);
        std::fill(Out.host_f32_mut(), Out.host_f32_mut() + static_cast<long long>(R) * D, 0.0f);
    }
    const float* y = Y.host_f32();
    const float* wt = Wt.host_f32();
    float* o = Out.host_f32_mut();
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < S; ++s) {
            const float a = wt[static_cast<long long>(r) * S + s];
            const float* yr = y + (static_cast<long long>(r) * S + s) * D;
            for (int d = 0; d < D; ++d) o[static_cast<long long>(r) * D + d] += a * yr[d];
        }
}

void quantize_gguf(const ::brotensor::Tensor& X, Dtype q, ::brotensor::Tensor& Y) {
    fp32(X, "quantize_gguf");
    if (Y.rows != X.rows || Y.cols != X.cols || Y.dtype != q) Y.resize(X.rows, X.cols, q);
    if (q == Dtype::Q4_K) ::brotensor::quantize_q4k_host(X.host_f32(), X.rows, X.cols, Y.data);
    else ::brotensor::quantize_q8_0_host(X.host_f32(), X.rows, X.cols, Y.data);
}

void qsa_select(const ::brotensor::Tensor& Scores, const ::brotensor::Tensor& Pos, int ratio, int k,
                ::brotensor::Tensor& Idx) {
    const int64_t ncol64 = static_cast<int64_t>(k) * ratio + ratio - 1;
    if (ncol64 < 0 || ncol64 > INT32_MAX) {
        throw std::runtime_error("qsa_select: k*ratio + ratio - 1 overflows int");
    }
    const int R = Scores.rows, G = Scores.cols, ncol = static_cast<int>(ncol64);
    if (Idx.rows != R || Idx.cols != ncol || Idx.dtype != Dtype::INT32) Idx.resize(R, ncol, Dtype::INT32);
    if (R == 0) return;
    const float* s = Scores.host_f32();
    const int32_t pos0 = *static_cast<const int32_t*>(Pos.data);
    if (pos0 < 0) {
        throw std::runtime_error("qsa_select: negative start position");
    }
    auto* idx = static_cast<int32_t*>(Idx.data);
    std::vector<int> order;
    for (int r = 0; r < R; ++r) {
        const int64_t pos = static_cast<int64_t>(pos0) + r;
        const int64_t cg = (pos + 1) / ratio;
        const int cgv = static_cast<int>(std::min<int64_t>(cg, G));
        int32_t* o = idx + static_cast<long long>(r) * ncol;
        std::fill(o, o + ncol, -1);
        order.resize(static_cast<std::size_t>(cgv));
        for (int g = 0; g < cgv; ++g) order[static_cast<std::size_t>(g)] = g;
        if (cgv > k) {
            const float* sr = s + static_cast<long long>(r) * G;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const float va = sr[a], vb = sr[b];
                const bool na = std::isnan(va), nb = std::isnan(vb);
                if (na != nb) return !na;
                if (na) return false;
                return va > vb;
            });
            order.resize(static_cast<std::size_t>(k));
            std::sort(order.begin(), order.end());
        }
        for (std::size_t i = 0; i < order.size(); ++i)
            for (int t = 0; t < ratio; ++t) o[i * ratio + t] = order[i] * ratio + t;
        for (int t = 0; t < ratio - 1; ++t)
            if (cg * ratio + t <= pos) o[k * ratio + t] = static_cast<int32_t>(cg * ratio + t);
    }
}

void attention_indexed(const ::brotensor::Tensor& Q, const ::brotensor::Tensor& K, const ::brotensor::Tensor& V,
                       const ::brotensor::Tensor& Idx, int nq, int nkv, ::brotensor::Tensor& O) {
    fp32(Q, "attention_indexed");
    const int R = Q.rows, hd = Q.cols / nq, n = Idx.cols, ldk = K.cols, grp = nq / nkv;
    out(O, R, Q.cols);
    const float *q = Q.host_f32(), *k = K.host_f32(), *v = V.host_f32();
    const auto* idx = static_cast<const int32_t*>(Idx.data);
    float* o = O.host_f32_mut();
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<double> p(static_cast<std::size_t>(n));
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < nq; ++h) {
            const float* qr = q + static_cast<long long>(r) * Q.cols + h * hd;
            const int kof = (h / grp) * hd;
            double m = -1e300;
            for (int j = 0; j < n; ++j) {
                const int id = idx[static_cast<long long>(r) * n + j];
                if (id < 0) continue;
                if (id >= K.rows) throw std::runtime_error("attention_indexed: index out of range");
                double d = 0.0;
                for (int e = 0; e < hd; ++e) d += static_cast<double>(qr[e]) * k[static_cast<long long>(id) * ldk + kof + e];
                p[static_cast<std::size_t>(j)] = d * scale;
                m = std::max(m, d * scale);
            }
            double l = 0.0;
            for (int j = 0; j < n; ++j) {
                const int id = idx[static_cast<long long>(r) * n + j];
                p[static_cast<std::size_t>(j)] = id < 0 ? 0.0 : std::exp(p[static_cast<std::size_t>(j)] - m);
                l += p[static_cast<std::size_t>(j)];
            }
            float* orow = o + static_cast<long long>(r) * Q.cols + h * hd;
            for (int e = 0; e < hd; ++e) {
                double acc = 0.0;
                for (int j = 0; j < n; ++j) {
                    const int id = idx[static_cast<long long>(r) * n + j];
                    if (id >= 0) acc += p[static_cast<std::size_t>(j)] * v[static_cast<long long>(id) * ldk + kof + e];
                }
                orow[e] = l > 0.0 ? static_cast<float>(acc / l) : 0.0f;
            }
        }
}

}  // namespace

void register_cpu_moe_ops(::brotensor::detail::OpsVTable& ops) {
    ops.quantize_gguf = &quantize_gguf;
    ops.qsa_select = &qsa_select;
    ops.attention_indexed = &attention_indexed;
    ops.hyper_norm = &hyper_norm;
    ops.hyper_mix = &hyper_mix;
    ops.hyper_inject = &hyper_inject;
    ops.ple_gate = &ple_gate;
    ops.moe_route = &moe_route;
    ops.moe_linear = &moe_linear;
    ops.moe_combine = &moe_combine;
}

}  // namespace brotensor::detail::cpu
