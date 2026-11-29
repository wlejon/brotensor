// native_tensor_extra_nn.cpp — dense, recurrent & attention extra bindings:
// linearForwardBatchedEx, linearForwardBatchedFp16Act, matmulAbt, LSTM pair,
// GQA flash attention, packed-QKV encoder attention pair, Transformer-XL
// relative-position bias and RoPE variants.

#include "native_tensor_extra_util.h"
#include "api_internal.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace brotensor::api {

using namespace brotensor::api::extra;

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

// A LinearActivation value (brotensor/ops/linear.h).
inline void needAct(const char* label, int32_t act) {
    needRange(label, "act", act, brotensor::kLinearActNone, brotensor::kLinearActQuickGelu);
}

// A JS number carrying a `long long` element stride: whole and non-negative.
inline int64_t strideArg(const char* label, const char* name, double v) {
    if (!(v >= 0.0) || v != std::floor(v) || v > 9007199254740991.0) {
        setError(std::string(label) + ": " + name + " must be a non-negative whole number");
    }
    return static_cast<int64_t>(v);
}

// Elements a batch of `batch` slices of `slice` elements, `stride` apart, spans.
inline int64_t spanOf(int64_t batch, int64_t stride, int64_t slice) {
    if (batch <= 0 || slice <= 0) return 0;
    const int64_t head = prod({batch - 1, stride});
    if (head == INT64_MAX || head > INT64_MAX - slice) return INT64_MAX;
    return head + slice;
}

// The shape the LSTM pair shares: FP32 X / W_ih / W_hh, H and I from the
// weights, X (T*B, I). Answers H and I.
inline void lstmShapes(const char* lb, const Tensor* X, const Tensor* Wih, const Tensor* Whh,
                       int32_t T, int32_t B, int64_t& H, int64_t& I) {
    constexpr auto F = brotensor::Dtype::FP32;
    needDtype(lb, "X", X, F);
    needDtype(lb, "W_ih", Wih, F);
    needDtype(lb, "W_hh", Whh, F);
    if (T < 1 || B < 1) {
        setError(std::string(lb) + ": T and B must be >= 1");
    }
    if (Wih->rows < 4 || Wih->rows % 4 != 0) {
        setError(std::string(lb) + ": W_ih must have 4*H rows");
    }
    H = Wih->rows / 4;
    I = Wih->cols;
    if (Whh->rows != Wih->rows || Whh->cols != H) {
        setError(std::string(lb) + ": W_hh must be (4H, H) = (" + std::to_string(4 * H) + ", " +
                 std::to_string(H) + ")");
    }
    if (X->cols != I) {
        setError(std::string(lb) + ": X must be (T*B, I) with I = W_ih.cols = " + std::to_string(I));
    }
    needElems(lb, "X", X, prod({T, B, I}));
}

// QKV (L, 3*numHeads*headDim) float storage, seqBounds (L, 2) whose row r is
// a sequence [b0, b1) inside [0, L) containing r. Validates and extracts host
// ints BEFORE BROTENSOR_API_TRY.
inline void packedBoundsValidate(const char* lb, const Tensor* qkv, int32_t numHeads,
                                 const Tensor* sb, std::vector<int32_t>& vals) {
    needFloat(lb, "QKV", qkv);
    if (numHeads < 1 || qkv->cols % (3 * static_cast<int64_t>(numHeads)) != 0 || qkv->cols == 0) {
        setError(std::string(lb) + ": QKV.cols must be 3 * numHeads * headDim");
    }
    const int L = qkv->rows;
    if (sb->rows != L || sb->cols != 2) {
        setError(std::string(lb) + ": seqBounds must be (" + std::to_string(L) + ", 2)");
    }
    hostInt32(lb, "seqBounds", sb, prod({L, 2}), vals);
    for (int r = 0; r < L; ++r) {
        const int32_t b0 = vals[2 * static_cast<size_t>(r)];
        const int32_t b1 = vals[2 * static_cast<size_t>(r) + 1];
        if (b0 < 0 || b0 > r || b1 <= r || b1 > L) {
            setError(std::string(lb) + ": seqBounds row " + std::to_string(r) + " is [" + std::to_string(b0) +
                     ", " + std::to_string(b1) + "), which must lie in [0, " + std::to_string(L) +
                     ") and contain the row");
        }
    }
}

} // namespace

void installTensorExtraNn(bronze::Value ns) {
    ev::ObjectBuilder b(ns);

    // ---- batched linear with a fused epilogue ------------------------------
    b.def("linearForwardBatchedEx", 7, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "linearForwardBatchedEx";
        Tensor* w = requireTensor(argAt(a, 0), lb, "W");
        Tensor* bias = optionalTensor(argAt(a, 1), lb, "bias");
        Tensor* x = requireTensor(argAt(a, 2), lb, "X_BD");
        const int32_t act = intArg(argAt(a, 3), 0);
        const int32_t epilogue = intArg(argAt(a, 4), 0);
        Tensor* ws = optionalTensor(argAt(a, 5), lb, "workspace");
        Tensor* y = requireTensor(argAt(a, 6), lb, "Y_BD");

        needFloat(lb, "W", w);
        needSameDtype(lb, "X", x, w);
        needAct(lb, act);
        if (w->empty()) setError(std::string(lb) + ": W is empty");
        if (x->cols != w->cols) {
            setError(std::string(lb) + ": X has " + std::to_string(x->cols) + " columns, W has " +
                     std::to_string(w->cols));
        }
        optElems(lb, "bias", bias, w->rows, w);
        const int32_t base = epilogue & ~static_cast<int32_t>(brotensor::kLinearEpiFastAccum);
        if (base == brotensor::kLinearEpiAccumulate) {
            needSameDtype(lb, "Y", y, w);
            if (y->rows != x->rows || y->cols != w->rows) {
                setError(std::string(lb) + ": the accumulate epilogue needs Y already (" +
                         std::to_string(x->rows) + ", " + std::to_string(w->rows) + ")");
            }
        } else if (base == brotensor::kLinearEpiGeglu) {
            if (act != 0 || (w->rows & 1)) {
                setError(std::string(lb) + ": the GeGLU epilogue needs act 0 and an even W row count");
            }
        } else if (base != brotensor::kLinearEpiStore) {
            setError(std::string(lb) + ": unknown epilogue " + std::to_string(epilogue));
        }
        BROTENSOR_API_TRY
            brotensor::linear_forward_batched_ex(*w, bias, *x, act, epilogue, ws, *y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("linearForwardBatchedFp16Act", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "linearForwardBatchedFp16Act";
        Tensor* w = requireTensor(argAt(a, 0), lb, "W");
        Tensor* bias = optionalTensor(argAt(a, 1), lb, "bias");
        Tensor* x = requireTensor(argAt(a, 2), lb, "X_BD");
        const int32_t act = intArg(argAt(a, 3), 0);
        Tensor* y = requireTensor(argAt(a, 4), lb, "Y_BD");

        if (w->dtype != brotensor::Dtype::FP16 && w->dtype != brotensor::Dtype::BF16) {
            setError(std::string(lb) + ": W is " + dtypeToString(w->dtype) + ", expected fp16 or bf16");
        }
        needSameDtype(lb, "X", x, w);
        needAct(lb, act);
        if (x->cols != w->cols) {
            setError(std::string(lb) + ": X has " + std::to_string(x->cols) + " columns, W has " +
                     std::to_string(w->cols));
        }
        optElems(lb, "bias", bias, w->rows, w);
        BROTENSOR_API_TRY
            brotensor::linear_forward_batched_fp16_act(*w, bias, *x, act, *y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- batched A @ B^T ---------------------------------------------------
    b.def("matmulAbt", 12, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "matmulAbt";
        Tensor* A = requireTensor(argAt(a, 0), lb, "A");
        Tensor* B = requireTensor(argAt(a, 1), lb, "B");
        Tensor* C = requireTensor(argAt(a, 2), lb, "C");
        const int32_t batch = intArg(argAt(a, 3), 1);
        const int32_t M = intArg(argAt(a, 4), 0);
        const int32_t N = intArg(argAt(a, 5), 0);
        const int32_t K = intArg(argAt(a, 6), 0);
        const double strideA = numArg(argAt(a, 7), static_cast<double>(M) * K);
        const double strideB = numArg(argAt(a, 8), static_cast<double>(N) * K);
        const double strideC = numArg(argAt(a, 9), static_cast<double>(M) * N);
        Tensor* bias = optionalTensor(argAt(a, 10), lb, "bias");
        const int32_t act = intArg(argAt(a, 11), 0);

        if (A->dtype != brotensor::Dtype::FP16 && A->dtype != brotensor::Dtype::BF16) {
            setError(std::string(lb) + ": A is " + dtypeToString(A->dtype) + ", expected fp16 or bf16");
        }
        needSameDtype(lb, "B", B, A);
        needSameDtype(lb, "C", C, A);
        needAct(lb, act);
        if (batch < 1 || M < 0 || N < 0 || K < 0) {
            setError(std::string(lb) + ": batch must be >= 1 and M, N, K >= 0");
        }
        const int64_t sA = strideArg(lb, "strideA", strideA);
        const int64_t sB = strideArg(lb, "strideB", strideB);
        const int64_t sC = strideArg(lb, "strideC", strideC);
        needElems(lb, "A", A, spanOf(batch, sA, prod({M, K})));
        needElems(lb, "B", B, spanOf(batch, sB, prod({N, K})));
        needElems(lb, "C", C, spanOf(batch, sC, prod({M, N})));
        optElems(lb, "bias", bias, N, A);
        BROTENSOR_API_TRY
            brotensor::matmul_abt(*A, *B, *C, batch, M, N, K, sA, sB, sC, bias, act);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- LSTM (training forward + BPTT) ------------------------------------
    b.def("lstmForwardTrain", 14, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "lstmForwardTrain";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* W_ih = requireTensor(argAt(a, 1), lb, "W_ih");
        Tensor* W_hh = requireTensor(argAt(a, 2), lb, "W_hh");
        Tensor* b_ih = optionalTensor(argAt(a, 3), lb, "b_ih");
        Tensor* b_hh = optionalTensor(argAt(a, 4), lb, "b_hh");
        Tensor* h0 = optionalTensor(argAt(a, 5), lb, "h0");
        Tensor* c0 = optionalTensor(argAt(a, 6), lb, "c0");
        const int32_t T = intArg(argAt(a, 7), 0);
        const int32_t B = intArg(argAt(a, 8), 0);
        Tensor* Y = requireTensor(argAt(a, 9), lb, "Y");
        Tensor* gates = requireTensor(argAt(a, 10), lb, "gates");
        Tensor* C = requireTensor(argAt(a, 11), lb, "C");
        Tensor* hT = optionalTensor(argAt(a, 12), lb, "hT");
        Tensor* cT = optionalTensor(argAt(a, 13), lb, "cT");

        int64_t H = 0, I = 0;
        lstmShapes(lb, X, W_ih, W_hh, T, B, H, I);
        optF32Elems(lb, "b_ih", b_ih, 4 * H);
        optF32Elems(lb, "b_hh", b_hh, 4 * H);
        optF32Elems(lb, "h0", h0, prod({B, H}));
        optF32Elems(lb, "c0", c0, prod({B, H}));
        BROTENSOR_API_TRY
            brotensor::lstm_forward_train(*X, *W_ih, *W_hh, b_ih, b_hh, h0, c0, T, B,
                                          *Y, *gates, *C, hT, cT);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("lstmBackward", 18, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "lstmBackward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* W_ih = requireTensor(argAt(a, 1), lb, "W_ih");
        Tensor* W_hh = requireTensor(argAt(a, 2), lb, "W_hh");
        Tensor* h0 = optionalTensor(argAt(a, 3), lb, "h0");
        Tensor* c0 = optionalTensor(argAt(a, 4), lb, "c0");
        Tensor* Y = requireTensor(argAt(a, 5), lb, "Y");
        Tensor* gates = requireTensor(argAt(a, 6), lb, "gates");
        Tensor* C = requireTensor(argAt(a, 7), lb, "C");
        Tensor* dY = requireTensor(argAt(a, 8), lb, "dY");
        const int32_t T = intArg(argAt(a, 9), 0);
        const int32_t B = intArg(argAt(a, 10), 0);
        Tensor* dX = requireTensor(argAt(a, 11), lb, "dX");
        Tensor* dW_ih = requireTensor(argAt(a, 12), lb, "dW_ih");
        Tensor* dW_hh = requireTensor(argAt(a, 13), lb, "dW_hh");
        Tensor* db_ih = optionalTensor(argAt(a, 14), lb, "db_ih");
        Tensor* db_hh = optionalTensor(argAt(a, 15), lb, "db_hh");
        Tensor* dh0 = optionalTensor(argAt(a, 16), lb, "dh0");
        Tensor* dc0 = optionalTensor(argAt(a, 17), lb, "dc0");

        int64_t H = 0, I = 0;
        lstmShapes(lb, X, W_ih, W_hh, T, B, H, I);
        constexpr auto F = brotensor::Dtype::FP32;
        const int64_t TB = prod({T, B});
        optF32Elems(lb, "h0", h0, prod({B, H}));
        optF32Elems(lb, "c0", c0, prod({B, H}));
        needDtype(lb, "Y", Y, F);
        needElems(lb, "Y", Y, prod({TB, H}));
        needDtype(lb, "gates", gates, F);
        needElems(lb, "gates", gates, prod({TB, 4 * H}));
        needDtype(lb, "C", C, F);
        needElems(lb, "C", C, prod({TB, H}));
        needDtype(lb, "dY", dY, F);
        needElems(lb, "dY", dY, prod({TB, H}));
        needDtype(lb, "dW_ih", dW_ih, F);
        needElems(lb, "dW_ih", dW_ih, prod({4 * H, I}));
        needDtype(lb, "dW_hh", dW_hh, F);
        needElems(lb, "dW_hh", dW_hh, prod({4 * H, H}));
        optF32Elems(lb, "db_ih", db_ih, 4 * H);
        optF32Elems(lb, "db_hh", db_hh, 4 * H);
        BROTENSOR_API_TRY
            brotensor::lstm_backward(*X, *W_ih, *W_hh, h0, c0, *Y, *gates, *C, *dY, T, B,
                                     *dX, *dW_ih, *dW_hh, db_ih, db_hh, dh0, dc0);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- GQA flash attention -----------------------------------------------
    b.def("flashAttentionGqaForward", 8, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "flashAttentionGqaForward";
        Tensor* Q = requireTensor(argAt(a, 0), lb, "Q");
        Tensor* K = requireTensor(argAt(a, 1), lb, "K");
        Tensor* V = requireTensor(argAt(a, 2), lb, "V");
        Tensor* mask = optionalTensor(argAt(a, 3), lb, "mask");
        const int32_t numQHeads = intArg(argAt(a, 4), 1);
        const int32_t numKvHeads = intArg(argAt(a, 5), numQHeads);
        const bool causal = boolArg(argAt(a, 6), false);
        Tensor* O = requireTensor(argAt(a, 7), lb, "O");

        needFloat(lb, "Q", Q);
        needSameDtype(lb, "K", K, Q);
        needSameDtype(lb, "V", V, Q);
        if (numQHeads < 1 || numKvHeads < 1 || numQHeads % numKvHeads != 0) {
            setError(std::string(lb) + ": numKvHeads must divide numQHeads (both >= 1)");
        }
        if (Q->cols % numQHeads != 0) {
            setError(std::string(lb) + ": Q.cols must be numQHeads * headDim");
        }
        const int64_t hd = Q->cols / numQHeads;
        if (K->cols != numKvHeads * hd || V->cols != K->cols || V->rows != K->rows) {
            setError(std::string(lb) + ": K and V must both be (Lk, numKvHeads*headDim) with headDim " +
                     std::to_string(hd));
        }
        if (K->rows < Q->rows || (causal && K->rows != Q->rows)) {
            setError(std::string(lb) + ": needs Lk >= Lq (and Lk == Lq when causal)");
        }
        optF32Elems(lb, "mask", mask, K->rows);
        BROTENSOR_API_TRY
            brotensor::flash_attention_gqa_forward(*Q, *K, *V, maskPtr(mask),
                                                   numQHeads, numKvHeads, causal, *O);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- packed-QKV encoder attention --------------------------------------
    b.def("flashAttentionPackedQkvForward", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "flashAttentionPackedQkvForward";
        Tensor* QKV = requireTensor(argAt(a, 0), lb, "QKV");
        Tensor* seqBounds = requireTensor(argAt(a, 1), lb, "seqBounds");
        const int32_t numHeads = intArg(argAt(a, 2), 1);
        const int32_t window = intArg(argAt(a, 3), 0);
        Tensor* O = requireTensor(argAt(a, 4), lb, "O");

        std::vector<int32_t> vals;
        packedBoundsValidate(lb, QKV, numHeads, seqBounds, vals);
        BROTENSOR_API_TRY
            Tensor scratch;
            const Tensor& sb = int32Operand(*seqBounds, vals, scratch);
            brotensor::flash_attention_packed_qkv_forward(*QKV, sb, numHeads, window, *O);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("flashAttentionPackedQkvBackward", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "flashAttentionPackedQkvBackward";
        Tensor* QKV = requireTensor(argAt(a, 0), lb, "QKV");
        Tensor* dO = requireTensor(argAt(a, 1), lb, "dO");
        Tensor* seqBounds = requireTensor(argAt(a, 2), lb, "seqBounds");
        const int32_t numHeads = intArg(argAt(a, 3), 1);
        const int32_t window = intArg(argAt(a, 4), 0);
        Tensor* dQKV = requireTensor(argAt(a, 5), lb, "dQKV");

        needSameDtype(lb, "dO", dO, QKV);
        if (dO->rows != QKV->rows || static_cast<int64_t>(dO->cols) * 3 != QKV->cols) {
            setError(std::string(lb) + ": dO must be (L, numHeads*headDim), a third of QKV's width");
        }
        std::vector<int32_t> vals;
        packedBoundsValidate(lb, QKV, numHeads, seqBounds, vals);
        BROTENSOR_API_TRY
            Tensor scratch;
            const Tensor& sb = int32Operand(*seqBounds, vals, scratch);
            brotensor::flash_attention_packed_qkv_backward(*QKV, *dO, sb, numHeads, window, *dQKV);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- Transformer-XL relative-position bias -----------------------------
    b.def("relPosBiasXlForward", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "relPosBiasXlForward";
        Tensor* q = requireTensor(argAt(a, 0), lb, "Qv");
        Tensor* pk = requireTensor(argAt(a, 1), lb, "Pk");
        const int32_t numHeads = intArg(argAt(a, 2), 1);
        const int32_t headDim = intArg(argAt(a, 3), 0);
        Tensor* Bias = requireTensor(argAt(a, 4), lb, "Bias");

        constexpr auto F = brotensor::Dtype::FP32;
        needDtype(lb, "Qv", q, F);
        needDtype(lb, "Pk", pk, F);
        if (numHeads < 1 || headDim < 1 || q->cols != static_cast<int64_t>(numHeads) * headDim) {
            setError(std::string(lb) + ": Qv must be (T, numHeads*headDim)");
        }
        const int64_t T = q->rows;
        if (T < 1) setError(std::string(lb) + ": Qv is empty");
        if (pk->cols != q->cols || pk->rows < 2 * T - 1) {
            setError(std::string(lb) + ": Pk must be (2T-1, numHeads*headDim) = (" +
                     std::to_string(2 * T - 1) + ", " + std::to_string(q->cols) + ")");
        }
        needExtent(lb, "numHeads*T*T", prod({numHeads, T, T}));
        BROTENSOR_API_TRY
            brotensor::rel_pos_bias_xl_forward(*q, *pk, numHeads, headDim, *Bias);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- RoPE: per-head tables, packed QKV in place ------------------------
    b.def("ropeApplyPerhead", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "ropeApplyPerhead";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        Tensor* cosTbl = requireTensor(argAt(a, 1), lb, "cosTbl");
        Tensor* sinTbl = requireTensor(argAt(a, 2), lb, "sinTbl");
        const int32_t headDim = intArg(argAt(a, 3), 0);
        const int32_t numHeads = intArg(argAt(a, 4), 1);
        Tensor* Y = requireTensor(argAt(a, 5), lb, "Y");

        needFloat(lb, "X", x);
        if (headDim < 2 || (headDim & 1) || numHeads < 1 || x->cols != static_cast<int64_t>(numHeads) * headDim) {
            setError(std::string(lb) + ": X must be (L, numHeads*headDim) with headDim even");
        }
        const int64_t n = prod({x->rows, numHeads, headDim / 2});
        optF32Elems(lb, "cosTbl", cosTbl, n);
        optF32Elems(lb, "sinTbl", sinTbl, n);
        BROTENSOR_API_TRY
            brotensor::rope_apply_perhead(*x, *cosTbl, *sinTbl, headDim, numHeads, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("ropeQkvPackedInplace", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "ropeQkvPackedInplace";
        Tensor* qkv = requireTensor(argAt(a, 0), lb, "QKV");
        Tensor* ct = requireTensor(argAt(a, 1), lb, "cosTbl");
        Tensor* st = requireTensor(argAt(a, 2), lb, "sinTbl");
        Tensor* ps = requireTensor(argAt(a, 3), lb, "pos");
        const int32_t numHeads = intArg(argAt(a, 4), 1);
        const int32_t headDim = intArg(argAt(a, 5), 0);

        needFloat(lb, "QKV", qkv);
        if (headDim < 2 || (headDim & 1) || numHeads < 1 ||
            qkv->cols != 3 * static_cast<int64_t>(numHeads) * headDim) {
            setError(std::string(lb) + ": QKV must be (L, 3*numHeads*headDim) with headDim even");
        }
        constexpr auto F = brotensor::Dtype::FP32;
        needDtype(lb, "cosTbl", ct, F);
        needDtype(lb, "sinTbl", st, F);
        if (ct->cols != headDim / 2 || st->cols != headDim / 2) {
            setError(std::string(lb) + ": cosTbl / sinTbl must be (P, headDim/2)");
        }
        if (ps->rows != qkv->rows || ps->cols != 1) {
            setError(std::string(lb) + ": pos must be (" + std::to_string(qkv->rows) + ", 1)");
        }
        std::vector<int32_t> vals;
        hostInt32(lb, "pos", ps, qkv->rows, vals);
        needIndicesIn(lb, "pos", vals, qkv->rows, 0, std::min(ct->rows, st->rows));
        BROTENSOR_API_TRY
            Tensor scratch;
            brotensor::rope_qkv_packed_inplace(*qkv, *ct, *st, int32Operand(*ps, vals, scratch),
                                               numHeads, headDim);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });
}

} // namespace brotensor::api
