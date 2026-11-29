// CUDA decomposed 2D relative-position self-attention (SAM global + windowed)
// and Transformer-XL rel_pos_bias_xl_forward backed by Brass MIR -> PTX
// (MirKind::AttnSoftmax, Cast) + CUDA GEMMs / gather_rows.

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "ops_gemm_mir.h"
#include "ops_gemm_mma_mir.h"
#include "../vulkan/shaders/op_codes.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::detail::cuda {

using ::brotensor::Dtype;
using ::brotensor::Tensor;

// Defined in batched_ops.cu / gemm.cu / matmul.cu / concat.cu / ops_spatial.cpp.
void linear_forward_batched(const Tensor& W, const Tensor& bias, const Tensor& X_BD, Tensor& Y_BD);
void linear_forward_batched_fp16(const Tensor& W, const Tensor* bias, const Tensor& X_BD, Tensor& Y_BD);
void copy_d2d(const Tensor& src, int src_off, Tensor& dst, int dst_off, int n);
void copy_d2d_strided(const Tensor& src, int src_off, int src_pitch,
                      Tensor& dst, int dst_off, int dst_pitch, int width, int height);
void gather_rows(const Tensor& X, const Tensor& Idx, Tensor& Y);

namespace {

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

void require_fp(Dtype dt, const char* op) {
    if (dt != Dtype::FP32 && dt != Dtype::FP16 && dt != Dtype::BF16) {
        fail(op, "must be FP32, FP16, or BF16");
    }
}

const Tensor* present(const Tensor* t) noexcept {
    return (t && t->data && t->size() > 0) ? t : nullptr;
}

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

void project_typed(const Tensor& X, const Tensor& W, const Tensor* b, Tensor& Y,
                   const Tensor* zero_bias_f32) {
    if (X.dtype == Dtype::FP32) {
        linear_forward_batched(W, b ? *b : *zero_bias_f32, X, Y);
    } else {
        linear_forward_batched_fp16(W, b, X, Y);
    }
}

void sam_attention(const char* op, const Tensor& X, const Tensor& Wq, const Tensor* bq,
                   const Tensor& Wk, const Tensor* bk, const Tensor& Wv, const Tensor* bv,
                   const Tensor& Wo, const Tensor* bo, const Tensor& rel_h,
                   const Tensor& rel_w, int H, int grid_h, int grid_w, int window,
                   float scale_in, Tensor& O) {
    const Dtype dt = X.dtype;
    require_fp(dt, op);
    for (const Tensor* t : {&Wq, &Wk, &Wv, &Wo, &rel_h, &rel_w}) {
        need(op, t->dtype == dt, "Wq/Wk/Wv/Wo/rel_pos_h/rel_pos_w dtype must match X");
    }
    const int L = X.rows, D = X.cols;
    need(op, H > 0 && D % H == 0, "num_heads must divide D");
    need(op, grid_h > 0 && grid_w > 0 && grid_h * grid_w == L,
         "grid_h*grid_w must equal X.rows");
    for (const Tensor* t : {&Wq, &Wk, &Wv, &Wo}) {
        need(op, t->rows == D && t->cols == D, "Wq/Wk/Wv/Wo must be (D, D)");
    }
    const int dh = D / H;
    const int gh = window > 0 ? window : grid_h, gw = window > 0 ? window : grid_w;
    need(op, rel_h.rows == 2 * gh - 1 && rel_h.cols == dh,
         window > 0 ? "rel_pos_h must be (2*window-1, head_dim)"
                    : "rel_pos_h must be (2*grid_h-1, head_dim)");
    need(op, rel_w.rows == 2 * gw - 1 && rel_w.cols == dh,
         window > 0 ? "rel_pos_w must be (2*window-1, head_dim)"
                    : "rel_pos_w must be (2*grid_w-1, head_dim)");
    for (const Tensor* b : {bq, bk, bv, bo}) {
        if (present(b)) {
            need(op, b->dtype == dt && b->size() == D,
                 "biases must have D entries of X's dtype");
        }
    }
    if (O.rows != L || O.cols != D || O.dtype != dt) O.resize(L, D, dt);
    if (L == 0 || D == 0) return;
    need(op, gh <= 0xffff && gw <= 0xffff, "grid too large");

    const ::brotensor::Device dev = X.device;
    const std::size_t es = static_cast<std::size_t>(::brotensor::dtype_size_bytes(dt));
    const float scale = std::isnan(scale_in)
        ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(dh)))
        : scale_in;

    int U = 1;
    const int Lu = gh * gw;
    Tensor Xw, back;
    if (window > 0) {
        const int nwh = (grid_h + window - 1) / window;
        const int nww = (grid_w + window - 1) / window;
        U = nwh * nww;
        std::vector<std::int32_t> fwd(static_cast<std::size_t>(U) * Lu);
        std::vector<std::int32_t> inv(static_cast<std::size_t>(L));
        for (int a = 0; a < nwh; ++a) {
            for (int b = 0; b < nww; ++b) {
                for (int lh = 0; lh < window; ++lh) {
                    for (int lw = 0; lw < window; ++lw) {
                        const int h = a * window + lh, w = b * window + lw;
                        const int r = (a * nww + b) * Lu + lh * window + lw;
                        const bool in = h < grid_h && w < grid_w;
                        fwd[static_cast<std::size_t>(r)] = in ? (h * grid_w + w) : L;
                        if (in) inv[static_cast<std::size_t>(h * grid_w + w)] = r;
                    }
                }
            }
        }
        Tensor Xp = Tensor::zeros_on(dev, L + 1, D, dt);
        copy_d2d(X, 0, Xp, 0, L * D);
        const Tensor fi = Tensor::from_raw_bytes_on(
            dev, fwd.data(), U * Lu, 1, Dtype::INT32, fwd.size() * sizeof(std::int32_t));
        back = Tensor::from_raw_bytes_on(
            dev, inv.data(), L, 1, Dtype::INT32, inv.size() * sizeof(std::int32_t));
        Xw = Tensor::empty_on(dev, U * Lu, D, dt);
        gather_rows(Xp, fi, Xw);
    }
    const Tensor& Xu = (window > 0) ? Xw : X;
    const int R = U * Lu;

    Tensor zero_d;
    if (dt == Dtype::FP32) zero_d = Tensor::zeros_on(dev, D, 1, Dtype::FP32);
    Tensor Q = Tensor::empty_on(dev, R, D, dt);
    Tensor K = Tensor::empty_on(dev, R, D, dt);
    Tensor V = Tensor::empty_on(dev, R, D, dt);
    project_typed(Xu, Wq, present(bq), Q, dt == Dtype::FP32 ? &zero_d : nullptr);
    project_typed(Xu, Wk, present(bk), K, dt == Dtype::FP32 ? &zero_d : nullptr);
    project_typed(Xu, Wv, present(bv), V, dt == Dtype::FP32 ? &zero_d : nullptr);

    // Per head h, every unit u is one batch entry of a strided GEMM: the
    // head's columns are read in place (leading dimension D) and units sit
    // Lu * D apart, so there is no head split and no per-(unit, head) launch.
    // Scores and the rel-pos factors are laid out [h][u][Lu][...] — panel
    // b = h U + u at rows b Lu .. — the order the SAM softmax indexes. Score
    // and probability rows have pitch Lp (Lu rounded up to 8) so every row
    // starts 16-byte aligned for the tensor-core loads; P's pad columns are
    // zero, which the PV GEMM reads up to the next multiple of 8.
    const int ph = 2 * gh - 1, pw = 2 * gw - 1;
    const int Lp = (Lu + 7) & ~7;
    const long long rows_all = static_cast<long long>(H) * R;
    need(op, rows_all * Lp <= 0x7fffffffLL, "attention scores too large");
    Tensor Bh = Tensor::empty_on(dev, static_cast<int>(rows_all), ph, Dtype::FP32);
    Tensor Bw = Tensor::empty_on(dev, static_cast<int>(rows_all), pw, Dtype::FP32);
    Tensor S = Tensor::empty_on(dev, static_cast<int>(rows_all), Lp, Dtype::FP32);
    Tensor P_tmp;
    if (dt != Dtype::FP32) P_tmp = Tensor::zeros_on(dev, static_cast<int>(rows_all), Lp, dt);
    void* p_buf = (dt == Dtype::FP32) ? S.data : P_tmp.data;
    Tensor Yc = Tensor::empty_on(dev, R, D, dt);

    const long long LuD = static_cast<long long>(Lu) * D;
    const long long LuLp = static_cast<long long>(Lu) * Lp;
    const int sms = sm_count();
    auto off = [&](const void* p, long long elems, std::size_t esz) {
        return static_cast<const char*>(p) + elems * static_cast<long long>(esz);
    };
    for (int h = 0; h < H; ++h) {
        const void* qh = off(Q.data, static_cast<long long>(h) * dh, es);
        const void* kh = off(K.data, static_cast<long long>(h) * dh, es);
        float* bh = static_cast<float*>(Bh.data) + static_cast<long long>(h) * R * ph;
        float* bw = static_cast<float*>(Bw.data) + static_cast<long long>(h) * R * pw;
        float* sh = static_cast<float*>(S.data) + static_cast<long long>(h) * R * Lp;
        dispatch_mir_gemm_simt(qh, dt, rel_h.data, dt, bh, Dtype::FP32, nullptr, Dtype::FP32,
                               1, R, ph, dh, D, dh, ph, 0, 0, 0, false, false, EPI_STORE, 0, dev);
        dispatch_mir_gemm_simt(qh, dt, rel_w.data, dt, bw, Dtype::FP32, nullptr, Dtype::FP32,
                               1, R, pw, dh, D, dh, pw, 0, 0, 0, false, false, EPI_STORE, 0, dev);
        if (dt == Dtype::FP32 ||
            !mma_gemm::launch_mir_gemm_mma_strided(dt, qh, D, kh, D, sh, Lp, true, U, Lu, Lu, dh,
                                                   LuD, LuD, LuLp, sms)) {
            dispatch_mir_gemm_simt(qh, dt, kh, dt, sh, Dtype::FP32, nullptr, Dtype::FP32,
                                   U, Lu, Lu, dh, D, D, Lp, LuD, LuD, LuLp,
                                   false, false, EPI_STORE, 0, dev);
        }
    }

    CUfunction sm_fn = mir_function(
        {MirKind::AttnSoftmax, 2u, dt, Dtype::FP32, 1, Dtype::FP32, 0u});
    const std::uint32_t sm_bhs =
        static_cast<std::uint32_t>(gw) | (static_cast<std::uint32_t>(gh) << 16);
    const std::uint32_t sm_rows = static_cast<std::uint32_t>(rows_all);
    {
        const std::uintptr_t ptrs[] = {
            addr(S.data), addr(p_buf), addr(Bh.data), addr(Bw.data), 0};
        const std::int32_t ints[] = {
            static_cast<std::int32_t>(sm_rows), Lu, Lu, 0, Lp, Lp, 0,
            static_cast<std::int32_t>(sm_bhs)};
        const float flts[] = {scale};
        mir_dispatch_args(sm_fn, std::clamp(sm_rows, 1u, 65535u), 256u, ptrs, ints, flts);
    }

    // Y[u rows, h cols] = P[h][u] (Lu, Lu) @ V[u rows, h cols] (Lu, dh), written in place.
    for (int h = 0; h < H; ++h) {
        const void* p_h = off(p_buf, static_cast<long long>(h) * R * Lp, es);
        const void* v_h = off(V.data, static_cast<long long>(h) * dh, es);
        void* y_h = const_cast<char*>(off(Yc.data, static_cast<long long>(h) * dh, es));
        if (dt == Dtype::FP32 ||
            !mma_gemm::launch_mir_gemm_mma_nn_strided(dt, p_h, Lp, v_h, D, y_h, D, false, U, Lu, dh, Lu,
                                                      LuLp, LuD, LuD, sms)) {
            dispatch_mir_gemm_simt(p_h, dt, v_h, dt, y_h, dt, nullptr, dt, U, Lu, dh, Lu, Lp, D, D,
                                   LuLp, LuD, LuD, false, true, EPI_STORE, 0, dev);
        }
    }

    if (window > 0) {
        Tensor Ow = Tensor::empty_on(dev, R, D, dt);
        project_typed(Yc, Wo, present(bo), Ow, dt == Dtype::FP32 ? &zero_d : nullptr);
        gather_rows(Ow, back, O);
    } else {
        project_typed(Yc, Wo, present(bo), O, dt == Dtype::FP32 ? &zero_d : nullptr);
    }
}

}  // namespace

void self_attention_decomposed_rel_pos_forward(const Tensor& X, const Tensor& Wq, const Tensor* bq,
                                               const Tensor& Wk, const Tensor* bk,
                                               const Tensor& Wv, const Tensor* bv,
                                               const Tensor& Wo, const Tensor* bo,
                                               const Tensor& rel_pos_h, const Tensor& rel_pos_w,
                                               int num_heads, int grid_h, int grid_w,
                                               float scale, Tensor& O) {
    sam_attention("self_attention_decomposed_rel_pos_forward", X, Wq, bq, Wk, bk, Wv, bv,
                  Wo, bo, rel_pos_h, rel_pos_w, num_heads, grid_h, grid_w, 0, scale, O);
}

void self_attention_decomposed_rel_pos_windowed_forward(
    const Tensor& X, const Tensor& Wq, const Tensor* bq, const Tensor& Wk, const Tensor* bk,
    const Tensor& Wv, const Tensor* bv, const Tensor& Wo, const Tensor* bo,
    const Tensor& rel_pos_h, const Tensor& rel_pos_w, int num_heads, int grid_h, int grid_w,
    int window, float scale, Tensor& O) {
    constexpr const char* op = "self_attention_decomposed_rel_pos_windowed_forward";
    need(op, window > 0, "window must be >= 1");
    sam_attention(op, X, Wq, bq, Wk, bk, Wv, bv, Wo, bo, rel_pos_h, rel_pos_w,
                  num_heads, grid_h, grid_w, window, scale, O);
}

void rel_pos_bias_xl_forward(const Tensor& Qv, const Tensor& Pk, int num_heads,
                             int head_dim, Tensor& Bias) {
    constexpr const char* op = "rel_pos_bias_xl_forward";
    need(op, Qv.dtype == Dtype::FP32 && Pk.dtype == Dtype::FP32, "Qv and Pk must be FP32");
    const int T = Qv.rows, D = Qv.cols;
    need(op, num_heads > 0 && head_dim > 0 && num_heads * head_dim == D,
         "num_heads*head_dim must equal Qv.cols");
    need(op, Pk.cols == D && Pk.rows == 2 * T - 1, "Pk must be (2*Qv.rows - 1, Qv.cols)");
    if (Bias.rows != num_heads * T || Bias.cols != T || Bias.dtype != Dtype::FP32) {
        Bias.resize(num_heads * T, T, Dtype::FP32);
    }
    if (T == 0) return;
    const int P = 2 * T - 1;
    Tensor Qv_h = Tensor::empty_on(Qv.device, T, head_dim, Dtype::FP32);
    Tensor Pk_h = Tensor::empty_on(Qv.device, P, head_dim, Dtype::FP32);
    Tensor zb_p = Tensor::zeros_on(Qv.device, P, 1, Dtype::FP32);
    Tensor R_h = Tensor::empty_on(Qv.device, T, P, Dtype::FP32);
    for (int h = 0; h < num_heads; ++h) {
        copy_d2d_strided(Qv, h * head_dim, D, Qv_h, 0, head_dim, head_dim, T);
        copy_d2d_strided(Pk, h * head_dim, D, Pk_h, 0, head_dim, head_dim, P);
        linear_forward_batched(Pk_h, zb_p, Qv_h, R_h);
        if (T == 1) {
            copy_d2d(R_h, 0, Bias, h, 1);
        } else {
            copy_d2d_strided(R_h, T - 1, P - 1, Bias, h * T * T, T, T, T);
        }
    }
}

}  // namespace brotensor::detail::cuda
