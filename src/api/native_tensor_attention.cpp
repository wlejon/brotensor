#include "api_internal.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <string>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using Value = bronze::Value;
using brotensor::Tensor;

int32_t optInt(Value v, int32_t def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    double d = ev::toDouble(v);
    return std::isfinite(d) ? static_cast<int32_t>(static_cast<int64_t>(d)) : 0;
}

double optNum(Value v, double def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

bool optBool(Value v) {
    return !ev::isUndefined(v) && ev::toBool(v);
}

Tensor* optT(ev::Nullable<GpuTensorHandle> h) {
    return h.ptr ? &h.ptr->tensor : nullptr;
}

Tensor* propReq(ev::Persistent& opts, const char* key, const char* L) {
    return requireTensor(ev::getProperty(opts.get(), key), L, key);
}

Tensor* propOpt(ev::Persistent& opts, const char* key, const char* L) {
    return optionalTensor(ev::getProperty(opts.get(), key), L, key);
}

void needSquareProj(const char* L, const Tensor* X, const Tensor* Wq, const Tensor* Wk,
                    const Tensor* Wv, const Tensor* Wo) {
    const int64_t DD = elems({X->cols, X->cols});
    needOperands(L, X, {{"Wq", Wq, DD}, {"Wk", Wk, DD}, {"Wv", Wv, DD}, {"Wo", Wo, DD}});
}

void needCrossProj(const char* L, const Tensor* X, const Tensor* Ctx, const Tensor* Wq,
                   const Tensor* Wk, const Tensor* Wv, const Tensor* Wo) {
    const int64_t DD = elems({X->cols, X->cols});
    const int64_t DC = elems({X->cols, Ctx->cols});
    needSameDtype(L, "Ctx", Ctx, X);
    needOperands(L, X, {{"Wq", Wq, DD}, {"Wk", Wk, DC}, {"Wv", Wv, DC}, {"Wo", Wo, DD}});
}

void needMhaCaches(const char* L, const Tensor* X, int32_t numHeads,
                   const Tensor* dO, const Tensor* Qh, const Tensor* Kh, const Tensor* Vh,
                   const Tensor* Attnh, const Tensor* Yconcat) {
    const int64_t KD = elems({X->rows, X->cols});
    needOperands(L, X, {{"dO", dO, KD}, {"Qh", Qh, KD}, {"Kh", Kh, KD}, {"Vh", Vh, KD},
                        {"Attnh", Attnh, elems({numHeads, X->rows, X->rows})},
                        {"Yconcat", Yconcat, KD}});
}

void needSquareGrads(const char* L, const Tensor* X, const Tensor* dWq, const Tensor* dWk,
                     const Tensor* dWv, const Tensor* dWo) {
    const int64_t DD = elems({X->cols, X->cols});
    needOperands(L, X, {{"dWq", dWq, DD}, {"dWk", dWk, DD}, {"dWv", dWv, DD}, {"dWo", dWo, DD}});
}

void needFlashQkv(const char* L, const Tensor* Q, const Tensor* K, const Tensor* V,
                  int32_t numHeads, bool causal) {
    needHeads(L, Q->cols, numHeads);
    if (K->cols != Q->cols || V->cols != Q->cols || V->rows != K->rows) {
        setError(std::string(L) + ": Q is (Lq,D); K and V must both be (Lk,D)");
    }
    if (causal && Q->rows != K->rows) {
        setError(std::string(L) + ": causal attention needs Lq == Lk");
    }
    needSameDtype(L, "K", K, Q);
    needSameDtype(L, "V", V, Q);
}

// ---- single-head & multi-head attention ------------------------------------

void attnForward(GpuTensorHandle* X, GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv,
                 GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask, GpuTensorHandle* Q,
                 GpuTensorHandle* K, GpuTensorHandle* V, GpuTensorHandle* Attn,
                 GpuTensorHandle* Y_pre_Wo, GpuTensorHandle* O) {
    const char* L = "attentionForward";
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::attention_forward(*x, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                     maskPtr(mt), Q->tensor, K->tensor, V->tensor,
                                     Attn->tensor, Y_pre_Wo->tensor, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnBackward(GpuTensorHandle* dO, GpuTensorHandle* X, GpuTensorHandle* Q, GpuTensorHandle* K,
                  GpuTensorHandle* V, GpuTensorHandle* Attn, GpuTensorHandle* Y_pre_Wo,
                  GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv, GpuTensorHandle* Wo,
                  ev::Nullable<GpuTensorHandle> mask, GpuTensorHandle* dX, GpuTensorHandle* dWq,
                  GpuTensorHandle* dWk, GpuTensorHandle* dWv, GpuTensorHandle* dWo) {
    const char* L = "attentionBackward";
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    const int64_t ND = elems({x->rows, x->cols});
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needSquareGrads(L, x, &dWq->tensor, &dWk->tensor, &dWv->tensor, &dWo->tensor);
    needOperands(L, x, {{"dO", &dO->tensor, ND}, {"Q", &Q->tensor, ND}, {"K", &K->tensor, ND},
                        {"V", &V->tensor, ND}, {"Attn", &Attn->tensor, elems({x->rows, x->rows})},
                        {"Y_pre_Wo", &Y_pre_Wo->tensor, ND}});
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::attention_backward(dO->tensor, *x, Q->tensor, K->tensor, V->tensor,
                                      Attn->tensor, Y_pre_Wo->tensor,
                                      Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                      maskPtr(mt), dX->tensor, dWq->tensor, dWk->tensor,
                                      dWv->tensor, dWo->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnMhaForward(GpuTensorHandle* X, GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv,
                    GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask, Value numHeadsV,
                    GpuTensorHandle* Qh, GpuTensorHandle* Kh, GpuTensorHandle* Vh,
                    GpuTensorHandle* Attnh, GpuTensorHandle* Yconcat, GpuTensorHandle* O) {
    const char* L = "mhaForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::mha_forward(*x, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                               maskPtr(mt), numHeads, Qh->tensor, Kh->tensor, Vh->tensor,
                               Attnh->tensor, Yconcat->tensor, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnMhaBackward(GpuTensorHandle* dO, GpuTensorHandle* X, GpuTensorHandle* Qh, GpuTensorHandle* Kh,
                     GpuTensorHandle* Vh, GpuTensorHandle* Attnh, GpuTensorHandle* Yconcat,
                     GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv, GpuTensorHandle* Wo,
                     ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, GpuTensorHandle* dX,
                     GpuTensorHandle* dWq, GpuTensorHandle* dWk, GpuTensorHandle* dWv, GpuTensorHandle* dWo) {
    const char* L = "mhaBackward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needSquareGrads(L, x, &dWq->tensor, &dWk->tensor, &dWv->tensor, &dWo->tensor);
    needMhaCaches(L, x, numHeads, &dO->tensor, &Qh->tensor, &Kh->tensor, &Vh->tensor,
                  &Attnh->tensor, &Yconcat->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::mha_backward(dO->tensor, *x, Qh->tensor, Kh->tensor, Vh->tensor,
                                Attnh->tensor, Yconcat->tensor,
                                Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                maskPtr(mt), numHeads, dX->tensor, dWq->tensor, dWk->tensor,
                                dWv->tensor, dWo->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnSelfForward(GpuTensorHandle* X, GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv,
                     GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask, Value numHeadsV,
                     GpuTensorHandle* O) {
    const char* L = "selfAttentionForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::self_attention_forward(*x, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                          maskPtr(mt), numHeads, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnSelfForwardTrain(GpuTensorHandle* X, GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv,
                          GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask, Value numHeadsV,
                          GpuTensorHandle* Qh, GpuTensorHandle* Kh, GpuTensorHandle* Vh,
                          GpuTensorHandle* Attnh, GpuTensorHandle* Yconcat, GpuTensorHandle* O) {
    const char* L = "selfAttentionForwardTrain";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::self_attention_forward_train(*x, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                                maskPtr(mt), numHeads, Qh->tensor, Kh->tensor, Vh->tensor,
                                                Attnh->tensor, Yconcat->tensor, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnSelfBackward(GpuTensorHandle* dO, GpuTensorHandle* X, GpuTensorHandle* Qh, GpuTensorHandle* Kh,
                      GpuTensorHandle* Vh, GpuTensorHandle* Attnh, GpuTensorHandle* Yconcat,
                      GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv, GpuTensorHandle* Wo,
                      ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, GpuTensorHandle* dX,
                      GpuTensorHandle* dWq, GpuTensorHandle* dWk, GpuTensorHandle* dWv, GpuTensorHandle* dWo) {
    const char* L = "selfAttentionBackward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needSquareGrads(L, x, &dWq->tensor, &dWk->tensor, &dWv->tensor, &dWo->tensor);
    needMhaCaches(L, x, numHeads, &dO->tensor, &Qh->tensor, &Kh->tensor, &Vh->tensor,
                  &Attnh->tensor, &Yconcat->tensor);
    needMask(L, mt, x->rows);
    BROTENSOR_API_TRY
        brotensor::self_attention_backward(dO->tensor, *x, Qh->tensor, Kh->tensor, Vh->tensor,
                                           Attnh->tensor, Yconcat->tensor,
                                           Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                           maskPtr(mt), numHeads, dX->tensor, dWq->tensor, dWk->tensor,
                                           dWv->tensor, dWo->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnSelfBiasForward(GpuTensorHandle* X, GpuTensorHandle* Wq, GpuTensorHandle* Wk, GpuTensorHandle* Wv,
                         GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask,
                         ev::Nullable<GpuTensorHandle> attnBias, Value numHeadsV, Value scaleV,
                         GpuTensorHandle* O) {
    const char* L = "selfAttentionBiasForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const double scale = optNum(scaleV, 1.0);
    Tensor* x = &X->tensor;
    Tensor* mt = optT(mask);
    Tensor* bt = optT(attnBias);
    needHeads(L, x->cols, numHeads);
    needSquareProj(L, x, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, x->rows);
    needMask(L, bt, elems({numHeads, x->rows, x->rows}), "attnBias");
    BROTENSOR_API_TRY
        brotensor::self_attention_bias_forward(*x, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                               nullptr, nullptr, nullptr, nullptr,
                                               maskPtr(mt), bt, numHeads, static_cast<float>(scale),
                                               O->tensor);
    BROTENSOR_API_CATCH(L)
}

// ---- cross-attention -------------------------------------------------------

void attnCrossForward(GpuTensorHandle* X, GpuTensorHandle* Ctx, GpuTensorHandle* Wq, GpuTensorHandle* Wk,
                      GpuTensorHandle* Wv, GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask,
                      Value numHeadsV, GpuTensorHandle* O) {
    const char* L = "crossAttentionForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* ctx = &Ctx->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needCrossProj(L, x, ctx, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, ctx->rows);
    BROTENSOR_API_TRY
        brotensor::cross_attention_forward(*x, *ctx, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                           maskPtr(mt), numHeads, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnCrossForwardWithAttn(GpuTensorHandle* X, GpuTensorHandle* Ctx, GpuTensorHandle* Wq,
                              GpuTensorHandle* Wk, GpuTensorHandle* Wv, GpuTensorHandle* Wo,
                              ev::Nullable<GpuTensorHandle> mask, ev::Nullable<GpuTensorHandle> attnLogitBias,
                              Value numHeadsV, GpuTensorHandle* O, GpuTensorHandle* AttnAvg) {
    const char* L = "crossAttentionForwardWithAttn";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* ctx = &Ctx->tensor;
    Tensor* mt = optT(mask);
    Tensor* lbt = optT(attnLogitBias);
    needHeads(L, x->cols, numHeads);
    needCrossProj(L, x, ctx, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, ctx->rows);
    needMask(L, lbt, elems({x->rows, ctx->rows}), "attnLogitBias");
    BROTENSOR_API_TRY
        brotensor::cross_attention_forward_with_attn(*x, *ctx, Wq->tensor, Wk->tensor, Wv->tensor,
                                                     Wo->tensor, maskPtr(mt), lbt, numHeads,
                                                     O->tensor, AttnAvg->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnCrossForwardTrain(GpuTensorHandle* X, GpuTensorHandle* Ctx, GpuTensorHandle* Wq, GpuTensorHandle* Wk,
                           GpuTensorHandle* Wv, GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask,
                           Value numHeadsV, GpuTensorHandle* Qh, GpuTensorHandle* Kh, GpuTensorHandle* Vh,
                           GpuTensorHandle* Attnh, GpuTensorHandle* Yconcat, GpuTensorHandle* O) {
    const char* L = "crossAttentionForwardTrain";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* ctx = &Ctx->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needCrossProj(L, x, ctx, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needMask(L, mt, ctx->rows);
    BROTENSOR_API_TRY
        brotensor::cross_attention_forward_train(*x, *ctx, Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                                 maskPtr(mt), numHeads, Qh->tensor, Kh->tensor, Vh->tensor,
                                                 Attnh->tensor, Yconcat->tensor, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnCrossBackward(GpuTensorHandle* dO, GpuTensorHandle* X, GpuTensorHandle* Ctx, GpuTensorHandle* Qh,
                       GpuTensorHandle* Kh, GpuTensorHandle* Vh, GpuTensorHandle* Attnh,
                       GpuTensorHandle* Yconcat, GpuTensorHandle* Wq, GpuTensorHandle* Wk,
                       GpuTensorHandle* Wv, GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> mask,
                       Value numHeadsV, GpuTensorHandle* dX, GpuTensorHandle* dCtx, GpuTensorHandle* dWq,
                       GpuTensorHandle* dWk, GpuTensorHandle* dWv, GpuTensorHandle* dWo) {
    const char* L = "crossAttentionBackward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    Tensor* x = &X->tensor;
    Tensor* ctx = &Ctx->tensor;
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needCrossProj(L, x, ctx, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    const int64_t QD = elems({x->rows, x->cols});
    const int64_t KD = elems({ctx->rows, x->cols});
    const int64_t DD = elems({x->cols, x->cols});
    const int64_t DC = elems({x->cols, ctx->cols});
    needOperands(L, x, {{"dO", &dO->tensor, QD}, {"Qh", &Qh->tensor, QD}, {"Kh", &Kh->tensor, KD},
                        {"Vh", &Vh->tensor, KD}, {"Attnh", &Attnh->tensor, elems({numHeads, x->rows, ctx->rows})},
                        {"Yconcat", &Yconcat->tensor, QD}, {"dWq", &dWq->tensor, DD},
                        {"dWk", &dWk->tensor, DC}, {"dWv", &dWv->tensor, DC}, {"dWo", &dWo->tensor, DD}});
    needMask(L, mt, ctx->rows);
    BROTENSOR_API_TRY
        brotensor::cross_attention_backward(dO->tensor, *x, *ctx, Qh->tensor, Kh->tensor, Vh->tensor,
                                            Attnh->tensor, Yconcat->tensor,
                                            Wq->tensor, Wk->tensor, Wv->tensor, Wo->tensor,
                                            maskPtr(mt), numHeads, dX->tensor, dCtx->tensor,
                                            dWq->tensor, dWk->tensor, dWv->tensor, dWo->tensor);
    BROTENSOR_API_CATCH(L)
}

// ---- flash attention -------------------------------------------------------

void attnFlashForward(GpuTensorHandle* Q, GpuTensorHandle* K, GpuTensorHandle* V,
                      ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, Value causalV,
                      GpuTensorHandle* O) {
    const char* L = "flashAttentionForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const bool causal = optBool(causalV);
    Tensor* mt = optT(mask);
    needFlashQkv(L, &Q->tensor, &K->tensor, &V->tensor, numHeads, causal);
    needMask(L, mt, K->tensor.rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_forward(Q->tensor, K->tensor, V->tensor, maskPtr(mt),
                                           numHeads, causal, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnFlashWindowedForward(GpuTensorHandle* Q, GpuTensorHandle* K, GpuTensorHandle* V,
                              ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, Value windowV,
                              GpuTensorHandle* O) {
    const char* L = "flashAttentionWindowedForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const int32_t window = optInt(windowV, 0);
    Tensor* mt = optT(mask);
    needFlashQkv(L, &Q->tensor, &K->tensor, &V->tensor, numHeads, false);
    if (K->tensor.rows < Q->tensor.rows) setError("flashAttentionWindowedForward: needs Lk >= Lq");
    needMask(L, mt, K->tensor.rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_windowed_forward(Q->tensor, K->tensor, V->tensor, maskPtr(mt),
                                                    numHeads, window, O->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnFlashBackward(GpuTensorHandle* Q, GpuTensorHandle* K, GpuTensorHandle* V, GpuTensorHandle* O,
                       GpuTensorHandle* dO, ev::Nullable<GpuTensorHandle> mask, Value numHeadsV,
                       Value causalV, GpuTensorHandle* dQ, GpuTensorHandle* dK, GpuTensorHandle* dV) {
    const char* L = "flashAttentionBackward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const bool causal = optBool(causalV);
    Tensor* mt = optT(mask);
    needFlashQkv(L, &Q->tensor, &K->tensor, &V->tensor, numHeads, causal);
    needPair(L, "dO", &dO->tensor, &Q->tensor);
    needMask(L, mt, K->tensor.rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_backward(Q->tensor, K->tensor, V->tensor, O->tensor, dO->tensor,
                                            maskPtr(mt), numHeads, causal,
                                            dQ->tensor, dK->tensor, dV->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnFlashQkvoForward(GpuTensorHandle* X, ev::Nullable<GpuTensorHandle> Ctx,
                          GpuTensorHandle* Wq, ev::Nullable<GpuTensorHandle> bq,
                          GpuTensorHandle* Wk, ev::Nullable<GpuTensorHandle> bk,
                          GpuTensorHandle* Wv, ev::Nullable<GpuTensorHandle> bv,
                          GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> bo,
                          ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, Value causalV,
                          GpuTensorHandle* O) {
    const char* L = "flashAttentionQkvoForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const bool causal = optBool(causalV);
    Tensor* x = &X->tensor;
    Tensor* ctx = optT(Ctx);
    Tensor* kv = ctx ? ctx : x;
    Tensor* bqt = optT(bq);
    Tensor* bkt = optT(bk);
    Tensor* bvt = optT(bv);
    Tensor* bot = optT(bo);
    Tensor* mt = optT(mask);
    needHeads(L, x->cols, numHeads);
    needCrossProj(L, x, kv, &Wq->tensor, &Wk->tensor, &Wv->tensor, &Wo->tensor);
    needOperands(L, x, {{"bq", bqt, x->cols}, {"bk", bkt, x->cols},
                        {"bv", bvt, x->cols}, {"bo", bot, x->cols}});
    needMask(L, mt, kv->rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_qkvo_forward(*x, ctx, Wq->tensor, bqt, Wk->tensor, bkt,
                                                Wv->tensor, bvt, Wo->tensor, bot,
                                                maskPtr(mt), numHeads, causal, O->tensor);
    BROTENSOR_API_CATCH(L)
}

Value attnFlashQkvoBackward(Value, std::span<const Value> args) {
    const char* L = "flashAttentionQkvoBackward(opts)";
    if (args.empty() || !ev::isObject(arg(args, 0))) {
        ev::throwTypeError(std::string(L) + " — opts is an object; see docs");
    }
    ev::Persistent opts(arg(args, 0));
    Tensor* x = propReq(opts, "X", L);
    Tensor* ctx = propOpt(opts, "Ctx", L);
    Tensor* Wq = propReq(opts, "Wq", L);
    Tensor* bq = propOpt(opts, "bq", L);
    Tensor* Wk = propReq(opts, "Wk", L);
    Tensor* bk = propOpt(opts, "bk", L);
    Tensor* Wv = propReq(opts, "Wv", L);
    Tensor* bv = propOpt(opts, "bv", L);
    Tensor* Wo = propReq(opts, "Wo", L);
    Tensor* bo = propOpt(opts, "bo", L);
    Tensor* mask = propOpt(opts, "mask", L);
    int32_t numHeads = optInt(ev::getProperty(opts.get(), "numHeads"), 1);
    bool causal = optBool(ev::getProperty(opts.get(), "causal"));
    Tensor* dO = propReq(opts, "dO", L);
    Tensor* dX = propReq(opts, "dX", L);
    Tensor* dCtx = propOpt(opts, "dCtx", L);
    Tensor* dWq = propReq(opts, "dWq", L);
    Tensor* dbq = propOpt(opts, "dbq", L);
    Tensor* dWk = propReq(opts, "dWk", L);
    Tensor* dbk = propOpt(opts, "dbk", L);
    Tensor* dWv = propReq(opts, "dWv", L);
    Tensor* dbv = propOpt(opts, "dbv", L);
    Tensor* dWo = propReq(opts, "dWo", L);
    Tensor* dbo = propOpt(opts, "dbo", L);

    const char* fn = "flashAttentionQkvoBackward";
    const Tensor* kv = ctx ? ctx : x;
    needHeads(fn, x->cols, numHeads);
    needCrossProj(fn, x, kv, Wq, Wk, Wv, Wo);
    const int64_t D = x->cols;
    const int64_t DD = elems({D, D});
    const int64_t DC = elems({D, kv->cols});
    needOperands(fn, x, {{"bq", bq, D}, {"bk", bk, D}, {"bv", bv, D}, {"bo", bo, D},
                         {"dbq", dbq, D}, {"dbk", dbk, D}, {"dbv", dbv, D}, {"dbo", dbo, D},
                         {"dO", dO, elems({x->rows, D})},
                         {"dWq", dWq, DD}, {"dWk", dWk, DC}, {"dWv", dWv, DC}, {"dWo", dWo, DD}});
    needMask(fn, mask, kv->rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_qkvo_backward(*x, ctx, *Wq, bq, *Wk, bk, *Wv, bv, *Wo, bo,
                                                 maskPtr(mask), numHeads, causal, *dO,
                                                 *dX, dCtx, *dWq, dbq, *dWk, dbk, *dWv, dbv, *dWo, dbo);
    BROTENSOR_API_CATCH(fn)
    return ev::undefined();
}

void attnFlashProjectKv(GpuTensorHandle* ctx, GpuTensorHandle* Wk, ev::Nullable<GpuTensorHandle> bk,
                        GpuTensorHandle* Wv, ev::Nullable<GpuTensorHandle> bv,
                        GpuTensorHandle* K_out, GpuTensorHandle* V_out) {
    const char* L = "flashAttentionProjectKv";
    Tensor* c = &ctx->tensor;
    Tensor* wk = &Wk->tensor;
    Tensor* bkt = optT(bk);
    Tensor* bvt = optT(bv);
    const int64_t D = wk->rows;
    needOperands(L, c, {{"Wk", wk, elems({D, c->cols})}, {"Wv", &Wv->tensor, elems({D, c->cols})},
                        {"bk", bkt, D}, {"bv", bvt, D}});
    if (wk->cols != c->cols) setError("flashAttentionProjectKv: Wk must be (D, ctx.cols)");
    BROTENSOR_API_TRY
        brotensor::flash_attention_project_kv(*c, *wk, bkt, Wv->tensor, bvt, K_out->tensor, V_out->tensor);
    BROTENSOR_API_CATCH(L)
}

void attnFlashQWithKvCachedForward(GpuTensorHandle* X, GpuTensorHandle* K, GpuTensorHandle* V,
                                   GpuTensorHandle* Wq, ev::Nullable<GpuTensorHandle> bq,
                                   GpuTensorHandle* Wo, ev::Nullable<GpuTensorHandle> bo,
                                   ev::Nullable<GpuTensorHandle> mask, Value numHeadsV, Value causalV,
                                   GpuTensorHandle* O) {
    const char* L = "flashAttentionQWithKvCachedForward";
    const int32_t numHeads = optInt(numHeadsV, 1);
    const bool causal = optBool(causalV);
    Tensor* x = &X->tensor;
    Tensor* kt = &K->tensor;
    Tensor* vt = &V->tensor;
    Tensor* bqt = optT(bq);
    Tensor* bot = optT(bo);
    Tensor* mt = optT(mask);
    const int64_t D = x->cols;
    needHeads(L, D, numHeads);
    if (kt->cols != D || vt->cols != D || vt->rows != kt->rows) {
        setError("flashAttentionQWithKvCachedForward: K and V must both be (Lk, D)");
    }
    if (causal && x->rows != kt->rows) setError("flashAttentionQWithKvCachedForward: causal attention needs Lq == Lk");
    needOperands(L, x, {{"K", kt, 0}, {"V", vt, 0}, {"Wq", &Wq->tensor, elems({D, D})},
                        {"Wo", &Wo->tensor, elems({D, D})}, {"bq", bqt, D}, {"bo", bot, D}});
    needMask(L, mt, kt->rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_q_with_kv_cached_forward(*x, *kt, *vt, Wq->tensor, bqt,
                                                            Wo->tensor, bot, maskPtr(mt),
                                                            numHeads, causal, O->tensor);
    BROTENSOR_API_CATCH(L)
}

// ---- resblock --------------------------------------------------------------

struct ResblockCommon {
    Tensor* X;
    Tensor* gamma1;
    Tensor* beta1;
    Tensor* W1;
    Tensor* b1;
    Tensor* t_emb_shift;
    Tensor* gamma2;
    Tensor* beta2;
    Tensor* W2;
    Tensor* b2;
    Tensor* Wskip;
    Tensor* bskip;
    int32_t N;
    int32_t C_in;
    int32_t C_out;
    int32_t H;
    int32_t W;
    int32_t numGroups;
    double eps;
};

ResblockCommon readResblockCommon(ev::Persistent& opts, const char* optsLabel, const char* fnLabel) {
    ResblockCommon r{};
    r.X = propReq(opts, "X", optsLabel);
    r.gamma1 = propReq(opts, "gamma1", optsLabel);
    r.beta1 = propReq(opts, "beta1", optsLabel);
    r.W1 = propReq(opts, "W1", optsLabel);
    r.b1 = propOpt(opts, "b1", optsLabel);
    r.t_emb_shift = propOpt(opts, "t_emb_shift", optsLabel);
    r.gamma2 = propReq(opts, "gamma2", optsLabel);
    r.beta2 = propReq(opts, "beta2", optsLabel);
    r.W2 = propReq(opts, "W2", optsLabel);
    r.b2 = propOpt(opts, "b2", optsLabel);
    r.Wskip = propOpt(opts, "Wskip", optsLabel);
    r.bskip = propOpt(opts, "bskip", optsLabel);
    r.N = optInt(ev::getProperty(opts.get(), "N"), 0);
    r.C_in = optInt(ev::getProperty(opts.get(), "C_in"), 0);
    r.C_out = optInt(ev::getProperty(opts.get(), "C_out"), 0);
    r.H = optInt(ev::getProperty(opts.get(), "H"), 0);
    r.W = optInt(ev::getProperty(opts.get(), "W"), 0);
    r.numGroups = optInt(ev::getProperty(opts.get(), "numGroups"), 32);
    r.eps = optNum(ev::getProperty(opts.get(), "eps"), 0.00001);

    needPositive(fnLabel, {r.numGroups});
    needNonNegative(fnLabel, {r.N, r.C_in, r.C_out, r.H, r.W});
    if (r.C_in % r.numGroups != 0 || r.C_out % r.numGroups != 0) {
        setError(std::string(fnLabel) + ": numGroups must divide C_in and C_out");
    }
    if (r.C_in != r.C_out && !r.Wskip) {
        setError(std::string(fnLabel) + ": C_in != C_out needs a Wskip projection");
    }
    needOperands(fnLabel, r.X, {{"X", r.X, elems({r.N, r.C_in, r.H, r.W})},
                                {"gamma1", r.gamma1, r.C_in}, {"beta1", r.beta1, r.C_in},
                                {"W1", r.W1, elems({r.C_out, r.C_in, 9})}, {"b1", r.b1, r.C_out},
                                {"t_emb_shift", r.t_emb_shift, r.C_out},
                                {"gamma2", r.gamma2, r.C_out}, {"beta2", r.beta2, r.C_out},
                                {"W2", r.W2, elems({r.C_out, r.C_out, 9})}, {"b2", r.b2, r.C_out},
                                {"Wskip", r.Wskip, elems({r.C_out, r.C_in})},
                                {"bskip", r.bskip, r.C_out}});
    return r;
}

Value attnResblockForward(Value, std::span<const Value> args) {
    const char* L = "resblockForward(opts)";
    if (args.empty() || !ev::isObject(arg(args, 0))) {
        ev::throwTypeError(std::string(L) + " — see docs");
    }
    ev::Persistent opts(arg(args, 0));
    ResblockCommon c = readResblockCommon(opts, L, "resblockForward");
    Tensor* Y = propReq(opts, "Y", L);
    BROTENSOR_API_TRY
        brotensor::resblock_forward(*c.X, *c.gamma1, *c.beta1, *c.W1, c.b1, c.t_emb_shift,
                                    *c.gamma2, *c.beta2, *c.W2, c.b2, c.Wskip, c.bskip,
                                    c.N, c.C_in, c.C_out, c.H, c.W, c.numGroups,
                                    static_cast<float>(c.eps), *Y);
    BROTENSOR_API_CATCH("resblockForward")
    return ev::undefined();
}

Value attnResblockBackward(Value, std::span<const Value> args) {
    const char* L = "resblockBackward(opts)";
    if (args.empty() || !ev::isObject(arg(args, 0))) {
        ev::throwTypeError(std::string(L) + " — see docs");
    }
    ev::Persistent opts(arg(args, 0));
    ResblockCommon c = readResblockCommon(opts, L, "resblockBackward");
    Tensor* dY = propReq(opts, "dY", L);
    Tensor* dX = propReq(opts, "dX", L);
    Tensor* dGamma1 = propReq(opts, "dGamma1", L);
    Tensor* dBeta1 = propReq(opts, "dBeta1", L);
    Tensor* dW1 = propReq(opts, "dW1", L);
    Tensor* db1 = propOpt(opts, "db1", L);
    Tensor* dt_emb_shift = propOpt(opts, "dt_emb_shift", L);
    Tensor* dGamma2 = propReq(opts, "dGamma2", L);
    Tensor* dBeta2 = propReq(opts, "dBeta2", L);
    Tensor* dW2 = propReq(opts, "dW2", L);
    Tensor* db2 = propOpt(opts, "db2", L);
    Tensor* dWskip = propOpt(opts, "dWskip", L);
    Tensor* dbskip = propOpt(opts, "dbskip", L);

    needOperands("resblockBackward", c.X,
                 {{"dY", dY, elems({c.N, c.C_out, c.H, c.W})},
                  {"dGamma1", dGamma1, c.C_in}, {"dBeta1", dBeta1, c.C_in},
                  {"dW1", dW1, elems({c.C_out, c.C_in, 9})}, {"db1", db1, c.C_out},
                  {"dt_emb_shift", dt_emb_shift, c.C_out},
                  {"dGamma2", dGamma2, c.C_out}, {"dBeta2", dBeta2, c.C_out},
                  {"dW2", dW2, elems({c.C_out, c.C_out, 9})}, {"db2", db2, c.C_out},
                  {"dWskip", dWskip, elems({c.C_out, c.C_in})}, {"dbskip", dbskip, c.C_out}});
    BROTENSOR_API_TRY
        brotensor::resblock_backward(*c.X, *c.gamma1, *c.beta1, *c.W1, c.b1, c.t_emb_shift,
                                     *c.gamma2, *c.beta2, *c.W2, c.b2, c.Wskip, c.bskip,
                                     c.N, c.C_in, c.C_out, c.H, c.W, c.numGroups,
                                     static_cast<float>(c.eps), *dY, *dX,
                                     *dGamma1, *dBeta1, *dW1, db1, dt_emb_shift,
                                     *dGamma2, *dBeta2, *dW2, db2, dWskip, dbskip);
    BROTENSOR_API_CATCH("resblockBackward")
    return ev::undefined();
}

} // namespace

void installTensorAttention(bronze::Value ns) {
    ev::bindNamespace(ns, "bro.tensor")
        .fn<&attnForward>("attentionForward")
        .fn<&attnBackward>("attentionBackward")
        .fn<&attnMhaForward>("mhaForward")
        .fn<&attnMhaBackward>("mhaBackward")
        .fn<&attnSelfForward>("selfAttentionForward")
        .fn<&attnSelfForwardTrain>("selfAttentionForwardTrain")
        .fn<&attnSelfBackward>("selfAttentionBackward")
        .fn<&attnSelfBiasForward>("selfAttentionBiasForward")
        .fn<&attnCrossForward>("crossAttentionForward")
        .fn<&attnCrossForwardWithAttn>("crossAttentionForwardWithAttn")
        .fn<&attnCrossForwardTrain>("crossAttentionForwardTrain")
        .fn<&attnCrossBackward>("crossAttentionBackward")
        .fn<&attnFlashForward>("flashAttentionForward")
        .fn<&attnFlashWindowedForward>("flashAttentionWindowedForward")
        .fn<&attnFlashBackward>("flashAttentionBackward")
        .fn<&attnFlashQkvoForward>("flashAttentionQkvoForward")
        .rawFn("flashAttentionQkvoBackward", 1, &attnFlashQkvoBackward)
        .fn<&attnFlashProjectKv>("flashAttentionProjectKv")
        .fn<&attnFlashQWithKvCachedForward>("flashAttentionQWithKvCachedForward")
        .rawFn("resblockForward", 1, &attnResblockForward)
        .rawFn("resblockBackward", 1, &attnResblockBackward);
}

} // namespace brotensor::api
