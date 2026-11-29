// native_tensor_attn2.cpp — the second attention family of bro.tensor:
// decomposed 2D rel-pos self-attention (global + windowed), packed
// variable-length flash attention, the gated delta rule and M-RoPE, bound
// directly onto `bro.tensor` via bronze::embed.

#include "api_internal.h"
#include "native_tensor_extra_util.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

int32_t argInt(ev::Value v, int32_t def = 0) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    double d = ev::toDouble(v);
    if (!std::isfinite(d) || d == 0.0) return 0;
    if (d >= -2147483648.0 && d <= 2147483647.0) {
        return static_cast<int32_t>(std::trunc(d));
    }
    double m = std::fmod(std::trunc(d), 4294967296.0);
    if (m >= 2147483648.0) m -= 4294967296.0;
    else if (m < -2147483648.0) m += 4294967296.0;
    return static_cast<int32_t>(m);
}

double argNum(ev::Value v, double def = 0.0) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

// The varlen / M-RoPE ops take `const int32_t*` streams (device pointers on
// CUDA/Metal, host on CPU) whose VALUES address rows of the other operands.
// Validation reads the stream back before BROTENSOR_API_TRY; materialize()
// produces the INT32 device operand inside BROTENSOR_API_TRY.
struct IdxStream {
    const Tensor* tensor = nullptr;
    std::vector<int32_t> vals;
    Tensor scratch;
    const int32_t* ptr = nullptr;

    void materialize() {
        if (!tensor) return;
        ptr = static_cast<const int32_t*>(extra::int32Operand(*tensor, vals, scratch).data);
    }
};

// cu_seqlens: batch+1 non-decreasing prefix sums inside [0, total], each
// sequence at most maxLen long (the GPU kernels size their tiles from it).
void needCuSeq(const char* L, const char* name, const Tensor* t,
               int32_t batch, int64_t total, int32_t maxLen, IdxStream& s) {
    if (batch <= 0) return;
    if (!t) {
        setError(std::string(L) + ": " + name + " is required when batch > 0");
    }
    const int64_t n = static_cast<int64_t>(batch) + 1;
    extra::hostInt32(L, name, t, n, s.vals);
    extra::needIndicesIn(L, name, s.vals, n, 0, total + 1);
    for (int32_t b = 0; b < batch; ++b) {
        const int64_t len = static_cast<int64_t>(s.vals[b + 1]) - s.vals[b];
        if (len < 0 || len > maxLen) {
            setError(std::string(L) + ": " + name + " sequence " + std::to_string(b) +
                     " has length " + std::to_string(len) + " (must be in [0, " +
                     std::to_string(maxLen) + "])");
        }
    }
    s.tensor = t;
}

// An M-RoPE position stream for an axis of width d: length L, every value a
// row of that axis's cos/sin tables.
void needPosStream(const char* L, const char* name, const Tensor* t, int32_t d,
                   int64_t rows, const Tensor* cosT, const Tensor* sinT, IdxStream& s) {
    if (d <= 0) return;
    if (!t) {
        setError(std::string(L) + ": " + name + " is required when its axis width is > 0");
    }
    extra::hostInt32(L, name, t, rows, s.vals);
    const int64_t maxPos = cosT->rows < sinT->rows ? cosT->rows : sinT->rows;
    extra::needIndicesIn(L, name, s.vals, rows, 0, maxPos);
    s.tensor = t;
}

// ---- SAM / ViTDet decomposed 2D rel-pos self-attention ---------------------

ev::Value jsSelfAttentionDecomposedRelPosForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "selfAttentionDecomposedRelPosForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* wq = requireTensor(arg(args, 1), L, "Wq");
    Tensor* bq = optionalTensor(arg(args, 2), L, "bq");
    Tensor* wk = requireTensor(arg(args, 3), L, "Wk");
    Tensor* bk = optionalTensor(arg(args, 4), L, "bk");
    Tensor* wv = requireTensor(arg(args, 5), L, "Wv");
    Tensor* bv = optionalTensor(arg(args, 6), L, "bv");
    Tensor* wo = requireTensor(arg(args, 7), L, "Wo");
    Tensor* bo = optionalTensor(arg(args, 8), L, "bo");
    Tensor* rph = requireTensor(arg(args, 9), L, "relPosH");
    Tensor* rpw = requireTensor(arg(args, 10), L, "relPosW");
    int32_t numHeads = argInt(arg(args, 11), 1);
    int32_t gridH = argInt(arg(args, 12), 0);
    int32_t gridW = argInt(arg(args, 13), 0);
    double scale = argNum(arg(args, 14), 1.0);
    Tensor* o = requireTensor(arg(args, 15), L, "O");
    BROTENSOR_API_TRY
        brotensor::self_attention_decomposed_rel_pos_forward(
            *x, *wq, bq, *wk, bk, *wv, bv, *wo, bo, *rph, *rpw,
            numHeads, gridH, gridW, static_cast<float>(scale), *o);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsSelfAttentionDecomposedRelPosWindowedForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "selfAttentionDecomposedRelPosWindowedForward";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* wq = requireTensor(arg(args, 1), L, "Wq");
    Tensor* bq = optionalTensor(arg(args, 2), L, "bq");
    Tensor* wk = requireTensor(arg(args, 3), L, "Wk");
    Tensor* bk = optionalTensor(arg(args, 4), L, "bk");
    Tensor* wv = requireTensor(arg(args, 5), L, "Wv");
    Tensor* bv = optionalTensor(arg(args, 6), L, "bv");
    Tensor* wo = requireTensor(arg(args, 7), L, "Wo");
    Tensor* bo = optionalTensor(arg(args, 8), L, "bo");
    Tensor* rph = requireTensor(arg(args, 9), L, "relPosH");
    Tensor* rpw = requireTensor(arg(args, 10), L, "relPosW");
    int32_t numHeads = argInt(arg(args, 11), 1);
    int32_t gridH = argInt(arg(args, 12), 0);
    int32_t gridW = argInt(arg(args, 13), 0);
    int32_t window = argInt(arg(args, 14), 0);
    double scale = argNum(arg(args, 15), 1.0);
    Tensor* o = requireTensor(arg(args, 16), L, "O");
    BROTENSOR_API_TRY
        brotensor::self_attention_decomposed_rel_pos_windowed_forward(
            *x, *wq, bq, *wk, bk, *wv, bv, *wo, bo, *rph, *rpw,
            numHeads, gridH, gridW, window, static_cast<float>(scale), *o);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- packed variable-length flash attention (Qwen-VL window attention) -----

ev::Value jsFlashAttentionVarlenForward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "flashAttentionVarlenForward";
    Tensor* q = requireTensor(arg(args, 0), L, "Q");
    Tensor* k = requireTensor(arg(args, 1), L, "K");
    Tensor* v = requireTensor(arg(args, 2), L, "V");
    Tensor* cuSeqQ = optionalTensor(arg(args, 3), L, "cuSeqQ");
    Tensor* cuSeqK = optionalTensor(arg(args, 4), L, "cuSeqK");
    int32_t batch = argInt(arg(args, 5), 0);
    int32_t maxQ = argInt(arg(args, 6), 0);
    int32_t maxK = argInt(arg(args, 7), 0);
    int32_t numHeads = argInt(arg(args, 8), 1);
    int32_t headDim = argInt(arg(args, 9), 0);
    bool causal = ev::toBool(arg(args, 10));
    Tensor* o = requireTensor(arg(args, 11), L, "O");
    needNonNegative(L, {batch, maxQ, maxK});
    IdxStream cq, ck;
    needCuSeq(L, "cuSeqQ", cuSeqQ, batch, q->rows, maxQ, cq);
    needCuSeq(L, "cuSeqK", cuSeqK, batch, k->rows, maxK, ck);
    BROTENSOR_API_TRY
        cq.materialize();
        ck.materialize();
        brotensor::flash_attention_varlen_forward(
            *q, *k, *v, cq.ptr, ck.ptr, batch, maxQ, maxK, numHeads, headDim, causal, *o);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsFlashAttentionVarlenBackward(ev::Value, std::span<const ev::Value> args) {
    const char* L = "flashAttentionVarlenBackward";
    Tensor* q = requireTensor(arg(args, 0), L, "Q");
    Tensor* k = requireTensor(arg(args, 1), L, "K");
    Tensor* v = requireTensor(arg(args, 2), L, "V");
    Tensor* o = requireTensor(arg(args, 3), L, "O");
    Tensor* dO = requireTensor(arg(args, 4), L, "dO");
    Tensor* cuSeqQ = optionalTensor(arg(args, 5), L, "cuSeqQ");
    Tensor* cuSeqK = optionalTensor(arg(args, 6), L, "cuSeqK");
    int32_t batch = argInt(arg(args, 7), 0);
    int32_t maxQ = argInt(arg(args, 8), 0);
    int32_t maxK = argInt(arg(args, 9), 0);
    int32_t numHeads = argInt(arg(args, 10), 1);
    int32_t headDim = argInt(arg(args, 11), 0);
    bool causal = ev::toBool(arg(args, 12));
    Tensor* dq = requireTensor(arg(args, 13), L, "dQ");
    Tensor* dk = requireTensor(arg(args, 14), L, "dK");
    Tensor* dv = requireTensor(arg(args, 15), L, "dV");
    needNonNegative(L, {batch, maxQ, maxK});
    needPair(L, "O", o, q);
    needPair(L, "dO", dO, q);
    IdxStream cq, ck;
    needCuSeq(L, "cuSeqQ", cuSeqQ, batch, q->rows, maxQ, cq);
    needCuSeq(L, "cuSeqK", cuSeqK, batch, k->rows, maxK, ck);
    BROTENSOR_API_TRY
        cq.materialize();
        ck.materialize();
        brotensor::flash_attention_varlen_backward(
            *q, *k, *v, *o, *dO, cq.ptr, ck.ptr, batch, maxQ, maxK,
            numHeads, headDim, causal, *dq, *dk, *dv);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- gated delta rule (linear attention — Qwen3-Next) ---------------------

ev::Value jsGatedDeltaRuleChunked(ev::Value, std::span<const ev::Value> args) {
    const char* L = "gatedDeltaRuleChunked";
    Tensor* q = requireTensor(arg(args, 0), L, "Q");
    Tensor* k = requireTensor(arg(args, 1), L, "K");
    Tensor* v = requireTensor(arg(args, 2), L, "V");
    Tensor* aRaw = requireTensor(arg(args, 3), L, "aRaw");
    Tensor* beta = requireTensor(arg(args, 4), L, "beta");
    Tensor* logA = requireTensor(arg(args, 5), L, "logA");
    int32_t numHeads = argInt(arg(args, 6), 1);
    int32_t d_k = argInt(arg(args, 7), 0);
    int32_t d_v = argInt(arg(args, 8), 0);
    Tensor* state = requireTensor(arg(args, 9), L, "state");
    Tensor* o = requireTensor(arg(args, 10), L, "O");
    BROTENSOR_API_TRY
        brotensor::gated_delta_rule_chunked(
            *q, *k, *v, *aRaw, *beta, *logA, numHeads, d_k, d_v, *state, *o);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

ev::Value jsGatedDeltaRuleStep(ev::Value, std::span<const ev::Value> args) {
    const char* L = "gatedDeltaRuleStep";
    Tensor* q = requireTensor(arg(args, 0), L, "Q");
    Tensor* k = requireTensor(arg(args, 1), L, "K");
    Tensor* v = requireTensor(arg(args, 2), L, "V");
    Tensor* aRaw = requireTensor(arg(args, 3), L, "aRaw");
    Tensor* beta = requireTensor(arg(args, 4), L, "beta");
    Tensor* logA = requireTensor(arg(args, 5), L, "logA");
    int32_t numHeads = argInt(arg(args, 6), 1);
    int32_t d_k = argInt(arg(args, 7), 0);
    int32_t d_v = argInt(arg(args, 8), 0);
    Tensor* state = requireTensor(arg(args, 9), L, "state");
    Tensor* o = requireTensor(arg(args, 10), L, "O");
    BROTENSOR_API_TRY
        brotensor::gated_delta_rule_step(
            *q, *k, *v, *aRaw, *beta, *logA, numHeads, d_k, d_v, *state, *o);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

// ---- M-RoPE (Qwen-VL multimodal rotary) -----------------------------------

ev::Value jsRopeApplyMrope(ev::Value, std::span<const ev::Value> args) {
    const char* L = "ropeApplyMrope";
    Tensor* x = requireTensor(arg(args, 0), L, "X");
    Tensor* cosT = requireTensor(arg(args, 1), L, "cosT");
    Tensor* sinT = requireTensor(arg(args, 2), L, "sinT");
    Tensor* cosH = requireTensor(arg(args, 3), L, "cosH");
    Tensor* sinH = requireTensor(arg(args, 4), L, "sinH");
    Tensor* cosW = requireTensor(arg(args, 5), L, "cosW");
    Tensor* sinW = requireTensor(arg(args, 6), L, "sinW");
    Tensor* posT = optionalTensor(arg(args, 7), L, "posT");
    Tensor* posH = optionalTensor(arg(args, 8), L, "posH");
    Tensor* posW = optionalTensor(arg(args, 9), L, "posW");
    int32_t headDim = argInt(arg(args, 10), 0);
    int32_t numHeads = argInt(arg(args, 11), 1);
    int32_t d_t = argInt(arg(args, 12), 0);
    int32_t d_h = argInt(arg(args, 13), 0);
    int32_t d_w = argInt(arg(args, 14), 0);
    Tensor* y = requireTensor(arg(args, 15), L, "Y");
    IdxStream pt, ph, pw;
    needPosStream(L, "posT", posT, d_t, x->rows, cosT, sinT, pt);
    needPosStream(L, "posH", posH, d_h, x->rows, cosH, sinH, ph);
    needPosStream(L, "posW", posW, d_w, x->rows, cosW, sinW, pw);
    BROTENSOR_API_TRY
        pt.materialize();
        ph.materialize();
        pw.materialize();
        brotensor::rope_apply_mrope(
            *x, *cosT, *sinT, *cosH, *sinH, *cosW, *sinW,
            pt.ptr, ph.ptr, pw.ptr, headDim, numHeads, d_t, d_h, d_w, *y);
    BROTENSOR_API_CATCH(L)
    return ev::undefined();
}

} // namespace

void installTensorAttn2(bronze::Value ns) {
    ev::ObjectBuilder b(ns);
    b.def("selfAttentionDecomposedRelPosForward", 16, &jsSelfAttentionDecomposedRelPosForward);
    b.def("selfAttentionDecomposedRelPosWindowedForward", 17, &jsSelfAttentionDecomposedRelPosWindowedForward);
    b.def("flashAttentionVarlenForward", 12, &jsFlashAttentionVarlenForward);
    b.def("flashAttentionVarlenBackward", 16, &jsFlashAttentionVarlenBackward);
    b.def("gatedDeltaRuleChunked", 11, &jsGatedDeltaRuleChunked);
    b.def("gatedDeltaRuleStep", 11, &jsGatedDeltaRuleStep);
    b.def("ropeApplyMrope", 16, &jsRopeApplyMrope);
}

} // namespace brotensor::api
