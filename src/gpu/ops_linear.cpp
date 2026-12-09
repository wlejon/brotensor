// Matrix ops on every GPU backend: matmul, matmul_abt, the linear family
// (with the bias / activation / accumulate / GeGLU / SwiGLU epilogues) and the
// GEMM backwards. Every op maps onto one or more gpu::gemm calls; the backend
// picks the kernel. Contracts are wider than the CPU's: FP32 / FP16 / BF16
// everywhere, FP32 activations against 16-bit weights in linear_forward /
// linear_forward_batched (the activations may be rounded to the weights'
// dtype for the matrix units, FP32 accumulation and output), matmul_abt
// strides taken literally (zero broadcasts).

#include "common.h"
#include "ops.h"

#include <brotensor/ops/linear.h>

namespace brotensor::gpu {

namespace {

void need_float(const Tensor& t, const char* op, const char* what) {
    if (!is_float(t.dtype)) fail(op, std::string(what) + " must be FP32, FP16 or BF16");
}

bool is16(Dtype dt) { return dt == Dtype::FP16 || dt == Dtype::BF16; }

// A bias operand: absent when null or empty; otherwise `n` elements of `dt`.
const void* bias_of(const Tensor* bias, long long n, Dtype dt, const char* op) {
    if (!bias || bias->size() == 0) return nullptr;
    if (bias->dtype != dt) fail(op, "bias dtype must match the output's");
    if (bias->size() != n) fail(op, "bias must have " + std::to_string(n) + " elements");
    return bias->data;
}

// Extent check: `need` elements must lie inside `t`.
void need_extent(const Tensor& t, long long need, const char* op, const char* what) {
    if (need > t.size()) {
        fail(op, std::string(what) + " is smaller than the shape and strides address (" + std::to_string(t.size()) +
                     " < " + std::to_string(need) + " elements)");
    }
}

void check_act(int act, const char* op) {
    if (act < 0 || act > LACT_QUICK_GELU) fail(op, "unknown activation " + std::to_string(act));
}

Gemm gemm_of(const char* op, Device dev, Dtype da, Dtype db, Dtype dc) {
    Gemm g;
    g.op = op;
    g.dev = dev;
    g.da = da;
    g.db = db;
    g.dc = dc;
    return g;
}

// Y(B, out) = X(B, in) W(out, in)^T with `epi` / `act`, Y already shaped. An
// FP32 X against 16-bit W may be rounded to W's dtype.
void linear(const char* op, const Tensor& W, const Tensor* bias, const Tensor& X, int act, int epi, Tensor& Y,
            Tensor* workspace = nullptr, bool fast_accum = false) {
    Gemm g = gemm_of(op, W.device, X.dtype, W.dtype, Y.dtype);
    g.a = X.data;
    g.b = W.data;
    g.c = Y.data;
    g.bias = bias_of(bias, W.rows, Y.dtype, op);
    g.m = X.rows;
    g.n = W.rows;
    g.k = X.cols;
    g.lda = X.cols;
    g.ldb = X.cols;
    g.ldc = Y.cols;
    g.epi = epi;
    g.act = act;
    // FP32 X over 16-bit weights may be rounded to the weights' dtype for the
    // tensor-core / cooperative-matrix kernels when the dims are 8-aligned;
    // ragged shapes keep X in FP32.
    g.round_a = X.dtype == Dtype::FP32 && is16(W.dtype) && X.cols % 8 == 0 && W.rows % 8 == 0;
    g.workspace = workspace;
    g.fast_accum = fast_accum;
    gemm(g);
}

void check_mixed(const Tensor& W, const Tensor& X, const char* op) {
    if (W.dtype != X.dtype && !(X.dtype == Dtype::FP32 && is16(W.dtype))) {
        fail(op, "W must share X's dtype, or be 16-bit against FP32 X");
    }
}

}  // namespace

// ─── matmul family ─────────────────────────────────────────────────────────

void matmul(const Tensor& A, const Tensor& B, Tensor& C) {
    constexpr const char* op = "matmul";
    need_float(A, op, "A");
    if (A.dtype != B.dtype) fail(op, "A and B must share dtype");
    const int M = A.rows, K = A.cols, N = B.cols;
    if (B.rows != K) fail(op, "shape mismatch (A.cols != B.rows)");
    if (C.rows != M || C.cols != N || C.dtype != A.dtype) C.resize(M, N, A.dtype);
    Gemm g = gemm_of(op, A.device, A.dtype, A.dtype, A.dtype);
    g.a = A.data;
    g.b = B.data;
    g.c = C.data;
    g.m = M;
    g.n = N;
    g.k = K;
    g.lda = K;
    g.ldb = N;
    g.ldc = N;
    g.nb = true;
    gemm(g);
}

namespace {

void matmul_abt(const Tensor& A, const Tensor& B, Tensor& C, int batch, int M, int N, int K, long long strideA,
                long long strideB, long long strideC, const Tensor* bias, int act) {
    constexpr const char* op = "matmul_abt";
    need_float(A, op, "A");
    if (A.dtype != B.dtype) fail(op, "A and B must share dtype");
    check_act(act, op);
    if (batch <= 0 || M == 0 || N == 0) return;
    if (M < 0 || N < 0 || K < 0) fail(op, "negative dimension");
    // C is resized only when its dtype differs or it cannot hold the batch at
    // the given stride.
    const long long c_extent = static_cast<long long>(batch - 1) * strideC + static_cast<long long>(M) * N;
    if (C.dtype != A.dtype || C.size() < c_extent) C.resize(batch > 1 ? batch * M : M, N, A.dtype);
    need_extent(A, static_cast<long long>(batch - 1) * strideA + static_cast<long long>(M) * K, op, "A");
    need_extent(B, static_cast<long long>(batch - 1) * strideB + static_cast<long long>(N) * K, op, "B");
    need_extent(C, c_extent, op, "C");
    Gemm g = gemm_of(op, A.device, A.dtype, A.dtype, A.dtype);
    g.a = A.data;
    g.b = B.data;
    g.c = C.data;
    g.bias = bias_of(bias, N, A.dtype, op);
    g.m = M;
    g.n = N;
    g.k = K;
    g.lda = K;
    g.ldb = K;
    g.ldc = N;
    g.batch = batch;
    g.sa = strideA;
    g.sb = strideB;
    g.sc = strideC;
    g.act = act;
    gemm(g);
}

void matmul_backward(const Tensor& A, const Tensor& B, const Tensor& dC, Tensor& dA, Tensor& dB) {
    constexpr const char* op = "matmul_backward";
    need_float(A, op, "A");
    if (B.dtype != A.dtype || dC.dtype != A.dtype || dA.dtype != A.dtype || dB.dtype != A.dtype) {
        fail(op, "dtype mismatch");
    }
    const int M = A.rows, K = A.cols, N = B.cols;
    if (B.rows != K) fail(op, "shape mismatch (A.cols != B.rows)");
    if (dC.rows != M || dC.cols != N) fail(op, "dC shape mismatch");
    if (dA.rows != M || dA.cols != K) fail(op, "dA must be pre-sized to (M, K)");
    if (dB.rows != K || dB.cols != N) fail(op, "dB must be pre-sized to (K, N)");
    if (M == 0 || N == 0 || K == 0) return;
    // dA(M, K) += dC(M, N) B(K, N)^T: B is already the NT operand.
    Gemm g = gemm_of(op, A.device, A.dtype, A.dtype, A.dtype);
    g.a = dC.data;
    g.lda = N;
    g.b = B.data;
    g.ldb = N;
    g.c = dA.data;
    g.ldc = K;
    g.m = M;
    g.n = K;
    g.k = N;
    g.epi = EPI_ACCUM;
    gemm(g);
    // dB(K, N) += A(M, K)^T dC(M, N): A transposed, dC stored (K' = M, N).
    Gemm h = g;
    h.a = A.data;
    h.lda = K;
    h.ta = true;
    h.b = dC.data;
    h.ldb = N;
    h.nb = true;
    h.c = dB.data;
    h.ldc = N;
    h.m = K;
    h.n = N;
    h.k = M;
    gemm(h);
}

// ─── linear family ─────────────────────────────────────────────────────────

void linear_forward(const Tensor& W, const Tensor& b, const Tensor& x, Tensor& y) {
    constexpr const char* op = "linear_forward";
    need_float(x, op, "x");
    const int out = W.rows, in = W.cols;
    if (x.size() != in) fail(op, "x must have W.cols elements");
    check_mixed(W, x, op);
    if (y.rows != out || y.cols != 1 || y.dtype != x.dtype) y.resize(out, 1, x.dtype);
    // x as one row (1, in), y as one row (1, out): the GEMV path.
    Tensor xr = Tensor::view(x.device, x.data, 1, in, x.dtype);
    Tensor yr = Tensor::view(y.device, y.data, 1, out, y.dtype);
    linear(op, W, &b, xr, 0, EPI_STORE, yr);
}

}  // namespace

void linear_forward_batched(const Tensor& W, const Tensor& bias, const Tensor& X, Tensor& Y) {
    constexpr const char* op = "linear_forward_batched";
    need_float(X, op, "X");
    if (W.cols != X.cols) fail(op, "shape mismatch (W.cols != X.cols)");
    check_mixed(W, X, op);
    if (Y.rows != X.rows || Y.cols != W.rows || Y.dtype != X.dtype) Y.resize(X.rows, W.rows, X.dtype);
    linear(op, W, &bias, X, 0, EPI_STORE, Y);
}

void linear_forward_batched_fp16_act(const Tensor& W, const Tensor* bias, const Tensor& X, int act, Tensor& Y) {
    constexpr const char* op = "linear_forward_batched_fp16_act";
    if (!is16(X.dtype)) fail(op, "X must be FP16 or BF16");
    if (W.dtype != X.dtype) fail(op, "W must share X's dtype");
    if (W.cols != X.cols) fail(op, "shape mismatch (W.cols != X.cols)");
    check_act(act, op);
    if (Y.rows != X.rows || Y.cols != W.rows || Y.dtype != X.dtype) Y.resize(X.rows, W.rows, X.dtype);
    linear(op, W, bias, X, act, EPI_STORE, Y);
}

void linear_forward_batched_fp16(const Tensor& W, const Tensor* bias, const Tensor& X, Tensor& Y) {
    gpu::linear_forward_batched_fp16_act(W, bias, X, 0, Y);
}

void linear_forward_batched_ex(const Tensor& W, const Tensor* bias, const Tensor& X, int act, int epilogue,
                               Tensor* workspace, Tensor& Y) {
    constexpr const char* op = "linear_forward_batched_ex";
    const bool fast_accum = (epilogue & kLinearEpiFastAccum) != 0;
    const int epi = epilogue & ~kLinearEpiFastAccum;
    need_float(X, op, "X");
    if (W.dtype != X.dtype) fail(op, "W must share X's dtype");
    if (W.cols != X.cols) fail(op, "X.cols must equal W.cols");
    check_act(act, op);
    if (epi < EPI_STORE || epi > EPI_SWIGLU) fail(op, "unknown epilogue");
    const int B = X.rows, N = W.rows;
    const bool glu = epi == EPI_GEGLU || epi == EPI_SWIGLU;
    if (glu && (act != 0 || N % 2 != 0)) fail(op, "geglu/swiglu needs act 0 and even W.rows");
    const int out = glu ? N / 2 : N;
    if (epi == EPI_ACCUM) {
        if (Y.rows != B || Y.cols != N || Y.dtype != X.dtype) fail(op, "accumulate needs Y (B, out) in X's dtype");
    } else if (Y.rows != B || Y.cols != out || Y.dtype != X.dtype) {
        Y.resize(B, out, X.dtype);
    }
    linear(op, W, bias, X, act, epi, Y, workspace, fast_accum);
}

// ─── backwards ─────────────────────────────────────────────────────────────

void linear_backward_batched(const Tensor& W, const Tensor& X, const Tensor& dY, Tensor& dX, Tensor& dW,
                             Tensor& dB) {
    constexpr const char* op = "linear_backward_batched";
    need_float(W, op, "W");
    if (X.dtype != W.dtype || dY.dtype != W.dtype || dW.dtype != W.dtype || dB.dtype != W.dtype) {
        fail(op, "all tensors must share dtype");
    }
    const int B = X.rows, in = W.cols, out = W.rows;
    if (X.cols != in || dY.rows != B || dY.cols != out) fail(op, "shape mismatch");
    if (dW.rows != out || dW.cols != in || dB.size() != out) fail(op, "dW / dB must be pre-sized");
    if (dX.rows != B || dX.cols != in || dX.dtype != W.dtype) dX.resize(B, in, W.dtype);
    if (B == 0) return;
    // dX(B, in) = dY(B, out) W(out, in): W is stored (K' = out, N' = in).
    Gemm g = gemm_of(op, W.device, W.dtype, W.dtype, W.dtype);
    g.a = dY.data;
    g.lda = out;
    g.b = W.data;
    g.ldb = in;
    g.nb = true;
    g.c = dX.data;
    g.ldc = in;
    g.m = B;
    g.n = in;
    g.k = out;
    gemm(g);
    // dW(out, in) += dY^T X: dY stored (K' = B, M' = out), X stored (K' = B, N' = in).
    Gemm h = g;
    h.a = dY.data;
    h.lda = out;
    h.ta = true;
    h.b = X.data;
    h.ldb = in;
    h.nb = true;
    h.c = dW.data;
    h.ldc = in;
    h.m = out;
    h.n = in;
    h.k = B;
    h.epi = EPI_ACCUM;
    gemm(h);
    // dB += column sums of dY (FP32 sum, one rounding).
    column_sum_accumulate(dY, dB);
}

namespace {

void linear_backward(const Tensor& W, const Tensor& x, const Tensor& dY, Tensor& dX, Tensor& dW, Tensor& dB) {
    constexpr const char* op = "linear_backward";
    const int out = W.rows, in = W.cols;
    if (x.size() != in || dY.size() != out) fail(op, "x / dY size mismatch");
    if (dX.size() != in || dX.dtype != W.dtype) dX.resize(in, 1, W.dtype);
    Tensor xr = Tensor::view(x.device, x.data, 1, in, x.dtype);
    Tensor dyr = Tensor::view(dY.device, dY.data, 1, out, dY.dtype);
    Tensor dxr = Tensor::view(dX.device, dX.data, 1, in, dX.dtype);
    gpu::linear_backward_batched(W, xr, dyr, dxr, dW, dB);
}

void check_compute(Dtype dt, const char* op) {
    if (!is_float(dt)) fail(op, "compute_dtype must be FP32, BF16, or FP16");
}

void linear_backward_batched_amp(const Tensor& W, const Tensor& X_BD, const Tensor& dY_BD, Dtype compute_dtype,
                                 Tensor& dX_BD, Tensor& dW, Tensor& dB) {
    constexpr const char* op = "linear_backward_batched_amp";
    need_float(W, op, "W");
    if (X_BD.dtype != Dtype::FP32 || dY_BD.dtype != Dtype::FP32 || dW.dtype != Dtype::FP32 ||
        dB.dtype != Dtype::FP32) {
        fail(op, "X_BD, dY_BD, dW, dB must be FP32");
    }
    check_compute(compute_dtype, op);
    const int B = X_BD.rows, in = W.cols, out = W.rows;
    if (X_BD.cols != in || dY_BD.rows != B || dY_BD.cols != out) fail(op, "shape mismatch");
    if (dW.rows != out || dW.cols != in || dB.size() != out) fail(op, "dW / dB must be pre-sized");
    if (dX_BD.rows != B || dX_BD.cols != in || dX_BD.dtype != Dtype::FP32) dX_BD.resize(B, in, Dtype::FP32);
    if (B == 0) return;

    if (compute_dtype == Dtype::FP32) {
        Tensor wf_buf;
        if (W.dtype != Dtype::FP32) cast(W, wf_buf, Dtype::FP32);
        gpu::linear_backward_batched(W.dtype == Dtype::FP32 ? W : wf_buf, X_BD, dY_BD, dX_BD, dW, dB);
        return;
    }

    Tensor w16_buf, x16, dy16;
    if (W.dtype != compute_dtype) cast(W, w16_buf, compute_dtype);
    const Tensor& w16 = (W.dtype == compute_dtype) ? W : w16_buf;
    cast(X_BD, x16, compute_dtype);
    cast(dY_BD, dy16, compute_dtype);

    Gemm g = gemm_of(op, W.device, compute_dtype, compute_dtype, Dtype::FP32);
    g.a = dy16.data;
    g.lda = out;
    g.b = w16.data;
    g.ldb = in;
    g.nb = true;
    g.c = dX_BD.data;
    g.ldc = in;
    g.m = B;
    g.n = in;
    g.k = out;
    gemm(g);

    Gemm h = g;
    h.a = dy16.data;
    h.lda = out;
    h.ta = true;
    h.b = x16.data;
    h.ldb = in;
    h.nb = true;
    h.c = dW.data;
    h.ldc = in;
    h.m = out;
    h.n = in;
    h.k = B;
    h.epi = EPI_ACCUM;
    gemm(h);

    column_sum_accumulate(dY_BD, dB);
}

void linear_forward_batched_amp(const Tensor& W, const Tensor& bias, const Tensor& X_BD, Dtype compute_dtype,
                                Tensor& Y_BD) {
    constexpr const char* op = "linear_forward_batched_amp";
    need_float(W, op, "W");
    if (X_BD.dtype != Dtype::FP32) fail(op, "X_BD must be FP32");
    if (W.cols != X_BD.cols) fail(op, "shape mismatch (W.cols != X_BD.cols)");
    check_compute(compute_dtype, op);
    if (compute_dtype == Dtype::FP32) {
        Tensor wf_buf;
        if (W.dtype != Dtype::FP32) cast(W, wf_buf, Dtype::FP32);
        gpu::linear_forward_batched(W.dtype == Dtype::FP32 ? W : wf_buf, bias, X_BD, Y_BD);
        return;
    }
    if (Y_BD.rows != X_BD.rows || Y_BD.cols != W.rows || Y_BD.dtype != Dtype::FP32) {
        Y_BD.resize(X_BD.rows, W.rows, Dtype::FP32);
    }
    Tensor w16_buf;
    if (W.dtype != compute_dtype) cast(W, w16_buf, compute_dtype);
    linear(op, W.dtype == compute_dtype ? W : w16_buf, &bias, X_BD, 0, EPI_STORE, Y_BD);
}

}  // namespace

void fill_vtable_linear(detail::OpsVTable& v) {
    fill(v.matmul, &matmul);
    fill(v.matmul_abt, &matmul_abt);
    fill(v.matmul_backward, &matmul_backward);
    fill(v.linear_forward, &linear_forward);
    fill(v.linear_forward_batched, &linear_forward_batched);
    fill(v.linear_forward_batched_amp, &linear_forward_batched_amp);
    fill(v.linear_forward_batched_fp16, &linear_forward_batched_fp16);
    fill(v.linear_forward_batched_fp16_act, &linear_forward_batched_fp16_act);
    fill(v.linear_forward_batched_ex, &linear_forward_batched_ex);
    fill(v.linear_backward, &linear_backward);
    fill(v.linear_backward_batched, &linear_backward_batched);
    fill(v.linear_backward_batched_amp, &linear_backward_batched_amp);
}

}  // namespace brotensor::gpu
