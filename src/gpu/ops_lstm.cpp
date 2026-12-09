// LSTM on every GPU backend: the inference recurrence (lstm_recurrence) and
// training, lstm_forward_train and lstm_backward (BPTT), FP32 as the CPU
// reference (src/cpu/lstm.cpp): PyTorch layout W_ih (4H, I), W_hh (4H, H),
// gates [i | f | g | o]; gates holds the post-activation values, C the cell
// states, Y the hidden states (T B rows, row t B + b); parameter gradients
// accumulate, dX / dh0 / dc0 are overwritten.
//
// Forward: one GEMM for X W_ih^T + b_ih over all T B rows, then per step an
// accumulating GEMM of h_{t-1} W_hh^T into that step's rows and the pointwise
// cell (MirKind::Lstm LS_FWD). Backward: per step (in reverse) the pointwise
// gradient into dZ and dh_{t-1} = dZ_t W_hh, then one GEMM each for
// dX = dZ W_ih, dW_ih += dZ^T X, dW_hh += dZ^T [h0; Y] and the bias column
// sums. The recurrence runs one LS_STEP launch a step, or, on a device that
// keeps the whole grid resident, one persistent launch for every step.

#include "common.h"
#include "ops.h"
#include "../kernels/mir_lstm.h"

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void need_f32(const char* op, const Tensor& t, const char* what) {
    if (t.dtype != Dtype::FP32) fail(op, std::string(what) + " must be FP32");
}

// An optional tensor: present iff non-null and non-empty, FP32 (rows, cols).
const Tensor* opt(const char* op, const Tensor* t, const char* what, int rows, int cols) {
    if (!t || t->size() == 0) return nullptr;
    need_f32(op, *t, what);
    if (t->rows != rows || t->cols != cols) fail(op, std::string(what) + " has wrong shape");
    return t;
}

void ensure_f32(Tensor& t, int rows, int cols, Device dev) {
    if (t.data == nullptr) t.device = dev;
    if (t.rows != rows || t.cols != cols || t.dtype != Dtype::FP32) t.resize(rows, cols, Dtype::FP32);
}

char* row_ptr(const Tensor& t, long long row) {
    return static_cast<char*>(t.data) + static_cast<std::size_t>(row) * t.cols * 4u;
}

// C(m, n) (+)= A(m, k) op B, FP32; nb: B stored (k, n), else (n, k).
void mm(const char* op, Device dev, const void* a, int lda, bool ta, const void* b, int ldb, bool nb, void* c,
        int ldc, int m, int n, int k, bool acc, const void* bias = nullptr) {
    if (m == 0 || n == 0 || k == 0) return;
    Gemm g;
    g.op = op;
    g.dev = dev;
    g.a = a;
    g.lda = lda;
    g.ta = ta;
    g.b = b;
    g.ldb = ldb;
    g.nb = nb;
    g.c = c;
    g.ldc = ldc;
    g.bias = bias;
    g.m = m;
    g.n = n;
    g.k = k;
    g.epi = acc ? EPI_ACCUM : EPI_STORE;
    gemm(g);
}

void lstm_cell(const char* op, Device dev, std::uint32_t mode, std::uint8_t flags, int B, int H, int t0,
               std::initializer_list<const void*> ptrs) {
    launch_args(launch_1d(op, dev, MirKey{MirKind::Lstm, mode, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags},
                          kernels::groups_1d(static_cast<std::uint32_t>(B * H), 1)),
                ptrs, {B, H, t0});
}

void lstm_forward_train(const Tensor& X, const Tensor& W_ih, const Tensor& W_hh, const Tensor* b_ih,
                        const Tensor* b_hh, const Tensor* h0, const Tensor* c0, int T, int B, Tensor& Y,
                        Tensor& gates, Tensor& C, Tensor* hT, Tensor* cT) {
    constexpr const char* op = "lstm_forward_train";
    need_f32(op, X, "X");
    need_f32(op, W_ih, "W_ih");
    need_f32(op, W_hh, "W_hh");
    const int H = W_hh.cols, I = W_ih.cols, G = 4 * H;
    if (T <= 0 || B <= 0) fail(op, "T and B must be > 0");
    if (W_ih.rows != G || W_hh.rows != G) fail(op, "W_ih/W_hh must have 4*H rows");
    if (X.rows != T * B || X.cols != I) fail(op, "X must be (T*B, I)");
    const Tensor* bih = opt(op, b_ih, "b_ih", G, 1);
    const Tensor* bhh = opt(op, b_hh, "b_hh", G, 1);
    const Tensor* h0p = opt(op, h0, "h0", B, H);
    const Tensor* c0p = opt(op, c0, "c0", B, H);
    const Device dev = X.device;
    ensure_f32(Y, T * B, H, dev);
    ensure_f32(gates, T * B, G, dev);
    ensure_f32(C, T * B, H, dev);
    if (hT) ensure_f32(*hT, B, H, dev);
    if (cT) ensure_f32(*cT, B, H, dev);

    // gates = X W_ih^T + b_ih for every step at once (pre-activations).
    mm(op, dev, X.data, I, false, W_ih.data, I, false, gates.data, G, T * B, G, I, false, bih ? bih->data : nullptr);
    const std::uint8_t flags = static_cast<std::uint8_t>((bhh ? 1u : 0u) | (c0p ? 2u : 0u));
    for (int t = 0; t < T; ++t) {
        const void* hprev = t > 0 ? row_ptr(Y, static_cast<long long>(t - 1) * B) : (h0p ? h0p->data : nullptr);
        if (hprev) {
            mm(op, dev, hprev, H, false, W_hh.data, H, false, row_ptr(gates, static_cast<long long>(t) * B), G, B, G,
               H, true);
        }
        lstm_cell(op, dev, LS_FWD, flags, B, H, t * B,
                  {gates.data, C.data, Y.data, bhh ? bhh->data : nullptr, c0p ? c0p->data : nullptr, nullptr,
                   nullptr, nullptr, nullptr});
    }
    if (hT) copy_d2d(Y, (T - 1) * B * H, *hT, 0, B * H);
    if (cT) copy_d2d(C, (T - 1) * B * H, *cT, 0, B * H);
}

void lstm_backward(const Tensor& X, const Tensor& W_ih, const Tensor& W_hh, const Tensor* h0, const Tensor* c0,
                   const Tensor& Y, const Tensor& gates, const Tensor& C, const Tensor& dY, int T, int B, Tensor& dX,
                   Tensor& dW_ih, Tensor& dW_hh, Tensor* db_ih, Tensor* db_hh, Tensor* dh0, Tensor* dc0) {
    constexpr const char* op = "lstm_backward";
    for (const Tensor* t : {&X, &W_ih, &W_hh, &Y, &gates, &C, &dY, static_cast<const Tensor*>(&dW_ih),
                            static_cast<const Tensor*>(&dW_hh)}) {
        need_f32(op, *t, "every operand");
    }
    const int H = W_hh.cols, I = W_ih.cols, G = 4 * H;
    if (T <= 0 || B <= 0) fail(op, "T and B must be > 0");
    if (W_ih.rows != G || W_hh.rows != G) fail(op, "W_ih/W_hh must have 4*H rows");
    if (X.rows != T * B || X.cols != I) fail(op, "X must be (T*B, I)");
    if (dY.rows != T * B || dY.cols != H) fail(op, "dY must be (T*B, H)");
    if (Y.rows != T * B || Y.cols != H || C.rows != T * B || C.cols != H || gates.rows != T * B || gates.cols != G) {
        fail(op, "Y / C / gates must be the forward's caches");
    }
    if (dW_ih.rows != G || dW_ih.cols != I) fail(op, "dW_ih must be (4H, I), zeroed");
    if (dW_hh.rows != G || dW_hh.cols != H) fail(op, "dW_hh must be (4H, H), zeroed");
    for (Tensor* db : {db_ih, db_hh}) {
        if (db && (db->dtype != Dtype::FP32 || db->rows != G || db->cols != 1)) fail(op, "db_ih/db_hh must be (4H, 1)");
    }
    const Tensor* h0p = opt(op, h0, "h0", B, H);
    const Tensor* c0p = opt(op, c0, "c0", B, H);
    const Device dev = X.device;
    ensure_f32(dX, T * B, I, dev);
    if (dh0) ensure_f32(*dh0, B, H, dev);
    if (dc0) ensure_f32(*dc0, B, H, dev);

    Tensor dZ = Tensor::empty_on(dev, T * B, G, Dtype::FP32);
    Tensor dh = Tensor::zeros_on(dev, B, H, Dtype::FP32);  // dL/dh_t arriving from step t + 1
    Tensor dc = Tensor::zeros_on(dev, B, H, Dtype::FP32);
    const std::uint8_t flags = static_cast<std::uint8_t>(c0p ? 2u : 0u);
    for (int t = T - 1; t >= 0; --t) {
        lstm_cell(op, dev, LS_BWD, flags, B, H, t * B,
                  {gates.data, C.data, nullptr, nullptr, c0p ? c0p->data : nullptr, dY.data, dZ.data, dh.data,
                   dc.data});
        // dh_{t-1} = dZ_t W_hh: W_hh stored (K = 4H, N = H).
        mm(op, dev, row_ptr(dZ, static_cast<long long>(t) * B), G, false, W_hh.data, H, true, dh.data, H, B, H, G,
           false);
    }
    if (dh0) copy_d2d(dh, 0, *dh0, 0, B * H);
    if (dc0) copy_d2d(dc, 0, *dc0, 0, B * H);

    // dX = dZ W_ih; dW_ih += dZ^T X; dW_hh += dZ_{t>0}^T Y_{t-1} (+ dZ_0^T h0).
    mm(op, dev, dZ.data, G, false, W_ih.data, I, true, dX.data, I, T * B, I, G, false);
    mm(op, dev, dZ.data, G, true, X.data, I, true, dW_ih.data, I, G, I, T * B, true);
    mm(op, dev, row_ptr(dZ, B), G, true, Y.data, H, true, dW_hh.data, H, G, H, (T - 1) * B, true);
    if (h0p) mm(op, dev, dZ.data, G, true, h0p->data, H, true, dW_hh.data, H, G, H, B, true);
    if (db_ih) column_sum_accumulate(dZ, *db_ih);
    if (db_hh) column_sum_accumulate(dZ, *db_hh);
}

// The inference recurrence, both directions in one launch (grid.y).
void lstm_recurrence(const Tensor& gates_f, const Tensor& W_hh_f, const Tensor* gates_r, const Tensor* W_hh_r,
                     Tensor& Y) {
    constexpr const char* op = "lstm_recurrence";
    const int T = gates_f.rows, H = W_hh_f.cols;
    const std::uint32_t dirs = gates_r ? 2u : 1u;
    const Device dev = gates_f.device;
    constexpr std::uint32_t kUnits = kernels::kLstmStepBlock / 32u;
    const std::uint32_t gx = (static_cast<std::uint32_t>(H) + kUnits - 1u) / kUnits;
    const void* gr = gates_r ? gates_r->data : gates_f.data;
    const void* wr = W_hh_r ? W_hh_r->data : W_hh_f.data;
    const std::uint32_t ni = (static_cast<std::uint32_t>(H) + 31u) / 32u;
    // Persistent: every step in one launch, the grid barriering between
    // steps, when every workgroup can be resident at once.
    if (T > 1 && ni <= 8u && static_cast<std::uint64_t>(gx) * dirs <= caps(dev).resident_groups) {
        Tensor bar = Tensor::zeros_on(dev, 1, static_cast<int>(dirs), Dtype::FP32);
        Launch l = launch_1d(op, dev,
                             MirKey{MirKind::Lstm, kernels::kLstmPersistOp | (ni << 8), gates_f.dtype, Dtype::FP32, 1,
                                    Dtype::FP32, 0},
                             gx);
        l.grid.y = dirs;
        launch_args(l, {gates_f.data, W_hh_f.data, gr, wr, Y.data, bar.data}, {T, H, Y.cols});
        return;
    }
    Tensor cell = Tensor::empty_on(dev, static_cast<int>(dirs), H, Dtype::FP32);
    Launch l = launch_1d(op, dev,
                         MirKey{MirKind::Lstm, std::uint32_t(LS_STEP), gates_f.dtype, Dtype::FP32, 1, Dtype::FP32, 0},
                         gx);
    l.grid.y = dirs;
    for (int step = 0; step < T; ++step) {
        launch_args(l, {gates_f.data, W_hh_f.data, gr, wr, Y.data, cell.data}, {T, H, step, Y.cols});
    }
}

}  // namespace

void fill_vtable_lstm(detail::OpsVTable& v) {
    fill(v.lstm_recurrence, &lstm_recurrence);
    fill(v.lstm_forward_train, &lstm_forward_train);
    fill(v.lstm_backward, &lstm_backward);
}

}  // namespace brotensor::gpu
