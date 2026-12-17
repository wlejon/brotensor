// Elementwise ops on every GPU backend: unary activations and math, their
// backwards, in-place scalar and binary ops, broadcast bias adds, dtype
// casts, the gated linear units and the row-vector ops (modulate,
// broadcast_mul). FP32 / FP16 / BF16 storage, FP32 arithmetic; outputs are
// resized to the input's shape and dtype, backwards overwrite dX, binary ops
// need equal sizes and dtypes except FP32 += FP16 in add_inplace.

#include "common.h"
#include "ops.h"

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

void unary(const char* op, const Tensor& x, Tensor& y, std::uint32_t code, float a = 0.0f, float b = 0.0f) {
    require_fp(x.dtype, op);
    if (&x != &y) ensure(y, x.rows, x.cols, x.dtype);
    const std::uint32_t n = count32(x, op);
    if (n == 0) return;
    const int lanes = kernels::vec_lanes(x.dtype, n, addr(x), addr(y));
    launch(launch_1d(op, x.device, {MirKind::Unary, code, x.dtype, x.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), 2.0 * n * dtype_size_bytes(x.dtype)),
           {x.data, y.data, n, a, b});
}

void binary(const char* op, Tensor& y, const Tensor& x, std::uint32_t code, float a = 0.0f, float b = 0.0f) {
    if (y.size() != x.size()) {
        fail(op, "size mismatch y=(" + std::to_string(y.rows) + "," + std::to_string(y.cols) + ") x=(" +
                     std::to_string(x.rows) + "," + std::to_string(x.cols) + ")");
    }
    require_fp(y.dtype, op);
    require_fp(x.dtype, op);
    if (y.dtype != x.dtype && !(code == BOP_ADD && y.dtype == Dtype::FP32 && x.dtype == Dtype::FP16)) {
        fail(op, "dtype mismatch");
    }
    const std::uint32_t n = count32(y, op);
    if (n == 0) return;
    const int lanes = kernels::vec_lanes_mixed(y.dtype, x.dtype, n, addr(y), addr(x));
    launch(launch_1d(op, y.device, {MirKind::Binary, code, y.dtype, x.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes),
                     static_cast<double>(n) * (2.0 * dtype_size_bytes(y.dtype) + dtype_size_bytes(x.dtype))),
           {y.data, x.data, n, a, b});
}

// dX = g(p, dY). p may be null (GOP_PASS).
void act_backward(const char* op, const Tensor* p, const Tensor& dY, Tensor& dX, std::uint32_t code,
                  float a = 0.0f) {
    require_fp(dY.dtype, op);
    if (p) {
        if (p->dtype != dY.dtype) fail(op, "dY.dtype must match the input's");
        if (p->size() != dY.size()) fail(op, "dY size must match the input's");
    }
    ensure(dX, dY.rows, dY.cols, dY.dtype);
    const std::uint32_t n = count32(dY, op);
    if (n == 0) return;
    const int lanes = kernels::vec_lanes(dY.dtype, n, addr(dY), addr(dX), addr(p));
    launch(launch_1d(op, dY.device, {MirKind::ActBwd, code, dY.dtype, dY.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), 3.0 * n * dtype_size_bytes(dY.dtype)),
           {data(p), dY.data, dX.data, n, a});
}

void bias_add(const char* op, Tensor& y, const Tensor& bias, std::uint32_t mode, std::uint32_t n, std::uint32_t dim,
              std::uint32_t l) {
    require_fp(y.dtype, op);
    if (y.dtype != bias.dtype) fail(op, "dtype mismatch");
    if (n == 0 || dim == 0) return;
    const int lanes = (mode == BIAS_ROW && dim % 4u == 0u) ? kernels::vec_lanes(y.dtype, dim, addr(y), addr(bias)) : 1;
    launch(launch_1d(op, y.device, {MirKind::Bias, mode, y.dtype, y.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), 2.0 * n * dtype_size_bytes(y.dtype)),
           {y.data, bias.data, n, dim, l});
}

void glu(const char* op, std::uint32_t code, const Tensor& X, const Tensor* dY, Tensor& out) {
    require_fp(X.dtype, op);
    if (X.cols % 2 != 0) fail(op, "X.cols must be even (2*D)");
    const int B = X.rows, D = X.cols / 2;
    if (dY) {
        if (dY->dtype != X.dtype || dY->size() != static_cast<long long>(B) * D) {
            fail(op, "dY must be (B, D) in X's dtype");
        }
        ensure(out, B, 2 * D, X.dtype);
    } else {
        ensure(out, B, D, X.dtype);
    }
    const std::uint32_t n = count32(out, op) / (dY ? 2u : 1u);
    if (n == 0) return;
    int lanes = 1;
    if (D % 4 == 0) {
        const auto du = static_cast<std::uint32_t>(D);
        const int max_l = kernels::vec_lanes(X.dtype, du, addr(X), addr(out), addr(dY));
        if (du % static_cast<std::uint32_t>(max_l) == 0u) lanes = max_l;
    }
    launch(launch_1d(op, X.device, {MirKind::Glu, code, X.dtype, X.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), (dY ? 5.0 : 3.0) * n * dtype_size_bytes(X.dtype)),
           {X.data, data(dY), out.data, n, static_cast<std::uint32_t>(D)});
}

void rowvec(const char* op, std::uint32_t code, const Tensor& X, const Tensor& v, const Tensor* w, Tensor& Y) {
    require_fp(X.dtype, op);
    if (v.dtype != X.dtype || (w && w->dtype != X.dtype)) fail(op, "vector operands must share X's dtype");
    if (v.size() != X.cols || (w && w->size() != X.cols)) fail(op, "vector operands have wrong element count");
    ensure(Y, X.rows, X.cols, X.dtype);
    const std::uint32_t n = count32(X, op);
    if (n == 0) return;
    const auto D = static_cast<std::uint32_t>(X.cols);
    const int lanes = (D % 4u == 0u) ? kernels::vec_lanes(X.dtype, D, addr(X), addr(v), addr(w), addr(Y)) : 1;
    launch(launch_1d(op, X.device, {MirKind::Rowvec, code, X.dtype, X.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), 2.0 * n * dtype_size_bytes(X.dtype)),
           {X.data, v.data, data(w), Y.data, n, D});
}

}  // namespace

void silu_forward(const Tensor& x, Tensor& y) { unary("silu_forward", x, y, UOP_SILU); }
void silu_backward(const Tensor& x, const Tensor& dY, Tensor& dX) {
    act_backward("silu_backward", &x, dY, dX, GOP_SILU);
}

namespace {

// ─── forward activations / math ────────────────────────────────────────────

#define BT_GPU_UNARY(fn, code) \
    void fn(const Tensor& x, Tensor& y) { unary(#fn, x, y, code); }
BT_GPU_UNARY(relu_forward, UOP_RELU)
BT_GPU_UNARY(tanh_forward, UOP_TANH)
BT_GPU_UNARY(sigmoid_forward, UOP_SIGMOID)
BT_GPU_UNARY(gelu_forward, UOP_GELU_TANH)
BT_GPU_UNARY(gelu_exact_forward, UOP_GELU_EXACT)
BT_GPU_UNARY(quick_gelu_forward, UOP_QUICK_GELU)
BT_GPU_UNARY(exp_forward, UOP_EXP)
BT_GPU_UNARY(log_forward, UOP_LOG)
BT_GPU_UNARY(sin_forward, UOP_SIN)
BT_GPU_UNARY(cos_forward, UOP_COS)
BT_GPU_UNARY(rsqrt_forward, UOP_RSQRT)
BT_GPU_UNARY(round_forward, UOP_ROUND)
BT_GPU_UNARY(sqrt_forward, UOP_SQRT)
BT_GPU_UNARY(abs_forward, UOP_ABS)
BT_GPU_UNARY(neg_forward, UOP_NEG)
BT_GPU_UNARY(relu_forward_batched, UOP_RELU)
BT_GPU_UNARY(tanh_forward_batched, UOP_TANH)
#undef BT_GPU_UNARY

void pow_scalar_forward(const Tensor& x, float exponent, Tensor& y) {
    unary("pow_scalar_forward", x, y, UOP_POW, exponent);
}

void elu_forward(const Tensor& x, float alpha, Tensor& y) { unary("elu_forward", x, y, UOP_ELU, alpha); }
void leaky_relu_forward(const Tensor& x, float slope, Tensor& y) {
    unary("leaky_relu_forward", x, y, UOP_LEAKY_RELU, slope);
}

// ─── backwards ─────────────────────────────────────────────────────────────

#define BT_GPU_GRAD(fn, code) \
    void fn(const Tensor& p, const Tensor& dY, Tensor& dX) { act_backward(#fn, &p, dY, dX, code); }
BT_GPU_GRAD(relu_backward, GOP_RELU)
BT_GPU_GRAD(tanh_backward, GOP_TANH)
BT_GPU_GRAD(sigmoid_backward, GOP_SIGMOID)
BT_GPU_GRAD(gelu_backward, GOP_GELU_TANH)
BT_GPU_GRAD(gelu_exact_backward, GOP_GELU_EXACT)
BT_GPU_GRAD(quick_gelu_backward, GOP_QUICK_GELU)
BT_GPU_GRAD(exp_backward, GOP_EXP)
BT_GPU_GRAD(log_backward, GOP_LOG)
BT_GPU_GRAD(sin_backward, GOP_SIN)
BT_GPU_GRAD(cos_backward, GOP_COS)
BT_GPU_GRAD(rsqrt_backward, GOP_RSQRT)
BT_GPU_GRAD(relu_backward_batched, GOP_RELU)
BT_GPU_GRAD(tanh_backward_batched, GOP_TANH)
#undef BT_GPU_GRAD

void elu_backward(const Tensor& x, const Tensor& dY, float alpha, Tensor& dX) {
    act_backward("elu_backward", &x, dY, dX, GOP_ELU, alpha);
}
void leaky_relu_backward(const Tensor& x, const Tensor& dY, float slope, Tensor& dX) {
    act_backward("leaky_relu_backward", &x, dY, dX, GOP_LEAKY_RELU, slope);
}
void round_backward(const Tensor& dY, Tensor& dX) { act_backward("round_backward", nullptr, dY, dX, GOP_PASS); }

// ─── in-place scalar / binary ──────────────────────────────────────────────

void add_scalar_inplace(Tensor& y, float s) { unary("add_scalar_inplace", y, y, UOP_ADD_SCALAR, s); }
void scale_inplace(Tensor& y, float s) { unary("scale_inplace", y, y, UOP_SCALE, s); }
void clamp(Tensor& y, float lo, float hi) { unary("clamp", y, y, UOP_CLAMP, lo, hi); }

void add_inplace_batched(Tensor& Y, const Tensor& X) {
    if (Y.dtype != X.dtype) fail("add_inplace_batched", "dtype mismatch");
    binary("add_inplace_batched", Y, X, BOP_ADD);
}
void mul_inplace(Tensor& y, const Tensor& x) { binary("mul_inplace", y, x, BOP_MUL); }
void div_inplace(Tensor& y, const Tensor& x) { binary("div_inplace", y, x, BOP_DIV); }
void sub_inplace(Tensor& y, const Tensor& x) { binary("sub_inplace", y, x, BOP_SUB); }
void max_inplace(Tensor& y, const Tensor& x) { binary("max_inplace", y, x, BOP_MAX); }
void min_inplace(Tensor& y, const Tensor& x) { binary("min_inplace", y, x, BOP_MIN); }
void axpby_inplace(Tensor& y, const Tensor& x, float a, float b) { binary("axpby_inplace", y, x, BOP_AXPBY, a, b); }

// ─── bias ──────────────────────────────────────────────────────────────────

void add_row_bias_inplace(Tensor& Y, const Tensor& bias) {
    constexpr const char* op = "add_row_bias_inplace";
    if (bias.size() != Y.cols) fail(op, "bias size != Y.cols");
    bias_add(op, Y, bias, BIAS_ROW, count32(Y, op), static_cast<std::uint32_t>(Y.cols), 1);
}

// ─── GLU and row-vector ops ────────────────────────────────────────────────

void swiglu_forward(const Tensor& X, Tensor& Y) { glu("swiglu_forward", GLU_SWIGLU, X, nullptr, Y); }
void geglu_forward(const Tensor& X, Tensor& Y) { glu("geglu_forward", GLU_GEGLU_TANH, X, nullptr, Y); }
void geglu_exact_forward(const Tensor& X, Tensor& Y) { glu("geglu_exact_forward", GLU_GEGLU_EXACT, X, nullptr, Y); }
void swiglu_backward(const Tensor& X, const Tensor& dY, Tensor& dX) {
    glu("swiglu_backward", GLU_SWIGLU_BWD, X, &dY, dX);
}
void geglu_backward(const Tensor& X, const Tensor& dY, Tensor& dX) {
    glu("geglu_backward", GLU_GEGLU_TANH_BWD, X, &dY, dX);
}
void geglu_exact_backward(const Tensor& X, const Tensor& dY, Tensor& dX) {
    glu("geglu_exact_backward", GLU_GEGLU_EXACT_BWD, X, &dY, dX);
}

void modulate(const Tensor& X, const Tensor& scale, const Tensor& shift, Tensor& Y) {
    rowvec("modulate", ROWVEC_MODULATE, X, scale, &shift, Y);
}
void broadcast_mul(const Tensor& X, const Tensor& v, Tensor& Y) { rowvec("broadcast_mul", ROWVEC_MUL, X, v, nullptr, Y); }

void broadcast_binary(const Tensor& A, const Tensor& B, int op_kind, Tensor& Y) {
    constexpr const char* op = "broadcast_binary";
    require_fp(A.dtype, op);
    if (B.dtype != A.dtype) fail(op, "A and B must have the same dtype");
    if (op_kind < 0 || op_kind > 3) fail(op, "op must be 0 (add), 1 (sub), 2 (mul), or 3 (div)");
    std::uint8_t bmode = 0;
    if (B.rows == A.rows && B.cols == A.cols) bmode = 3u;
    else if (B.rows == 1 && B.cols == A.cols) bmode = 0u;
    else if (B.rows == A.rows && B.cols == 1) bmode = 1u;
    else if (B.rows == 1 && B.cols == 1) bmode = 2u;
    else fail(op, "B shape must match (R,C), (1,C), (R,1), or (1,1)");
    ensure(Y, A.rows, A.cols, A.dtype);
    const std::uint32_t n = count32(A, op);
    if (n == 0) return;
    const auto D = static_cast<std::uint32_t>(A.cols);
    int lanes = 1;
    if (bmode == 3u) {
        lanes = kernels::vec_lanes(A.dtype, n, addr(A), addr(B), addr(Y));
    } else if (bmode == 0u && D % 4u == 0u) {
        lanes = kernels::vec_lanes(A.dtype, D, addr(A), addr(B), addr(Y));
    } else if (bmode == 2u) {
        lanes = kernels::vec_lanes(A.dtype, n, addr(A), addr(Y));
    }
    const std::uint32_t code = ROWVEC_BCAST_ADD + static_cast<std::uint32_t>(op_kind);
    launch(launch_1d(op, A.device, {MirKind::Rowvec, code, A.dtype, A.dtype, lanes8(lanes), Dtype::FP32, bmode},
                     kernels::groups_1d(n, lanes), 3.0 * n * dtype_size_bytes(A.dtype)),
           {A.data, B.data, nullptr, Y.data, n, D});
}

void where_forward(const Tensor& Cond, const Tensor& A, const Tensor& B, Tensor& Y) {
    constexpr const char* op = "where_forward";
    require_fp(A.dtype, op);
    if (Cond.dtype != A.dtype || B.dtype != A.dtype) fail(op, "Cond, A, and B must share dtype");
    if (Cond.size() != A.size() || B.size() != A.size()) fail(op, "Cond, A, and B must have equal size");
    ensure(Y, A.rows, A.cols, A.dtype);
    const std::uint32_t n = count32(A, op);
    if (n == 0) return;
    const int lanes = kernels::vec_lanes(A.dtype, n, addr(Cond), addr(A), addr(B), addr(Y));
    launch(launch_1d(op, A.device, {MirKind::Rowvec, ROWVEC_WHERE, A.dtype, A.dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes), 4.0 * n * dtype_size_bytes(A.dtype)),
           {Cond.data, A.data, B.data, Y.data, n, static_cast<std::uint32_t>(A.cols)});
}

}  // namespace

void add_inplace(Tensor& y, const Tensor& x) { binary("add_inplace", y, x, BOP_ADD); }

void add_channel_bias_inplace(Tensor& y, const Tensor& bias, int C, int L) {
    constexpr const char* op = "add_channel_bias_inplace";
    if (C < 0 || L < 0) fail(op, "negative dimension");
    if (static_cast<long long>(C) * L > y.size() || bias.size() < C) fail(op, "C * L exceeds y or C exceeds bias");
    bias_add(op, y, bias, BIAS_CHANNEL, static_cast<std::uint32_t>(C) * static_cast<std::uint32_t>(L),
             static_cast<std::uint32_t>(C), static_cast<std::uint32_t>(L));
}

void cast(const Tensor& src, Tensor& dst, Dtype out_dtype) {
    constexpr const char* op = "cast";
    if (dst.data == nullptr) dst.device = src.device;   // a fresh output lands beside its source
    ensure(dst, src.rows, src.cols, out_dtype);
    const std::uint32_t n = count32(src, op);
    if (n == 0) return;
    if (src.dtype == out_dtype) {
        copy_bytes(src.device, dst.data, src.data, src.bytes());
        return;
    }
    require_fp(src.dtype, op);
    require_fp(out_dtype, op);
    const int lanes = kernels::vec_lanes_mixed(src.dtype, out_dtype, n, addr(src), addr(dst));
    launch(launch_1d(op, src.device, {MirKind::Cast, 0, src.dtype, out_dtype, lanes8(lanes)},
                     kernels::groups_1d(n, lanes),
                     static_cast<double>(n) * (dtype_size_bytes(src.dtype) + dtype_size_bytes(out_dtype))),
           {src.data, dst.data, n});
}

void fill_vtable_elementwise(detail::OpsVTable& v) {
    fill(v.relu_forward, &relu_forward);
    fill(v.relu_forward_batched, &relu_forward_batched);
    fill(v.relu_backward, &relu_backward);
    fill(v.relu_backward_batched, &relu_backward_batched);
    fill(v.tanh_forward, &tanh_forward);
    fill(v.tanh_forward_batched, &tanh_forward_batched);
    fill(v.tanh_backward, &tanh_backward);
    fill(v.tanh_backward_batched, &tanh_backward_batched);
    fill(v.sigmoid_forward, &sigmoid_forward);
    fill(v.sigmoid_backward, &sigmoid_backward);
    fill(v.silu_forward, &silu_forward);
    fill(v.silu_backward, &silu_backward);
    fill(v.gelu_forward, &gelu_forward);
    fill(v.gelu_backward, &gelu_backward);
    fill(v.gelu_exact_forward, &gelu_exact_forward);
    fill(v.gelu_exact_backward, &gelu_exact_backward);
    fill(v.quick_gelu_forward, &quick_gelu_forward);
    fill(v.quick_gelu_backward, &quick_gelu_backward);
    fill(v.exp_forward, &exp_forward);
    fill(v.exp_backward, &exp_backward);
    fill(v.log_forward, &log_forward);
    fill(v.log_backward, &log_backward);
    fill(v.sin_forward, &sin_forward);
    fill(v.sin_backward, &sin_backward);
    fill(v.cos_forward, &cos_forward);
    fill(v.cos_backward, &cos_backward);
    fill(v.rsqrt_forward, &rsqrt_forward);
    fill(v.rsqrt_backward, &rsqrt_backward);
    fill(v.round_forward, &round_forward);
    fill(v.round_backward, &round_backward);
    fill(v.elu_forward, &elu_forward);
    fill(v.elu_backward, &elu_backward);
    fill(v.leaky_relu_forward, &leaky_relu_forward);
    fill(v.leaky_relu_backward, &leaky_relu_backward);

    fill(v.add_scalar_inplace, &add_scalar_inplace);
    fill(v.scale_inplace, &scale_inplace);
    fill(v.clamp, &clamp);
    fill(v.add_inplace, &add_inplace);
    fill(v.add_inplace_batched, &add_inplace_batched);
    fill(v.mul_inplace, &mul_inplace);
    fill(v.div_inplace, &div_inplace);
    fill(v.sub_inplace, &sub_inplace);
    fill(v.max_inplace, &max_inplace);
    fill(v.min_inplace, &min_inplace);
    fill(v.sqrt_forward, &sqrt_forward);
    fill(v.abs_forward, &abs_forward);
    fill(v.neg_forward, &neg_forward);
    fill(v.pow_scalar_forward, &pow_scalar_forward);
    fill(v.broadcast_binary, &broadcast_binary);
    fill(v.where_forward, &where_forward);
    fill(v.axpby_inplace, &axpby_inplace);

    fill(v.add_row_bias_inplace, &add_row_bias_inplace);
    fill(v.add_channel_bias_inplace, &add_channel_bias_inplace);
    fill(v.cast, &cast);

    fill(v.swiglu_forward, &swiglu_forward);
    fill(v.swiglu_backward, &swiglu_backward);
    fill(v.geglu_forward, &geglu_forward);
    fill(v.geglu_backward, &geglu_backward);
    fill(v.geglu_exact_forward, &geglu_exact_forward);
    fill(v.geglu_exact_backward, &geglu_exact_backward);
    fill(v.modulate, &modulate);
    fill(v.broadcast_mul, &broadcast_mul);
}

}  // namespace brotensor::gpu
