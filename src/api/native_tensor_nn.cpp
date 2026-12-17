#include "api_internal.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;
using Value = bronze::Value;
using brotensor::Tensor;
using brotensor::Dtype;

int32_t toI32Trunc(Value v) {
    double d = ev::toDouble(v);
    return std::isfinite(d) ? static_cast<int32_t>(static_cast<int64_t>(d)) : 0;
}

int32_t reqInt(Value v, const char* label, const char* name) {
    if (ev::isUndefined(v)) {
        ev::throwTypeError(std::string(label) + ": " + name + " is required");
    }
    return toI32Trunc(v);
}

int32_t optInt(Value v, int32_t def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return toI32Trunc(v);
}

double optNum(Value v, double def) {
    if (ev::isUndefined(v) || ev::isNull(v)) return def;
    return ev::toDouble(v);
}

void needRopeInput(const char* L, const Tensor* xt, int32_t headDim, int32_t numHeads) {
    needPositive(L, {headDim, numHeads});
    if (headDim % 2 != 0) {
        setError(std::string(L) + ": headDim must be even");
    }
    if (static_cast<int64_t>(xt->cols) != static_cast<int64_t>(numHeads) * headDim) {
        setError(std::string(L) + ": X has " + std::to_string(xt->cols) + " columns, numHeads*headDim is " +
                 std::to_string(static_cast<int64_t>(numHeads) * headDim));
    }
}

void needRopeTables(const char* L, const Tensor* xt, const Tensor* ct, const Tensor* st, int32_t headDim) {
    const int64_t n = elems({xt->rows, headDim / 2});
    needElems(L, "cosTbl", ct, n);
    needElems(L, "sinTbl", st, n);
    if (ct->dtype != Dtype::FP32 || st->dtype != Dtype::FP32) {
        setError(std::string(L) + ": cosTbl and sinTbl must be FP32");
    }
}

void needDecodeShapes(const char* L, const Tensor* qt, const Tensor* kt, const Tensor* vt,
                      int32_t numHeads, int32_t kvHeads) {
    needPositive(L, {numHeads, kvHeads});
    if (numHeads % kvHeads != 0 || qt->cols % numHeads != 0) {
        setError(std::string(L) + ": numKvHeads must divide numHeads, and numHeads Q.cols");
    }
    const int64_t headDim = qt->cols / numHeads;
    if (kt->cols != kvHeads * headDim || vt->cols != kvHeads * headDim || vt->rows != kt->rows) {
        setError(std::string(L) + ": K_cache/V_cache must both be (L_max, numKvHeads*headDim) with headDim = Q.cols/numHeads");
    }
    needSameDtype(L, "K_cache", kt, qt);
    needSameDtype(L, "V_cache", vt, qt);
}

// Run outside BROTENSOR_API_TRY for type/size checks, then inside BROTENSOR_API_TRY
// for device->host copy and range check (throwing std::runtime_error).
void validateEmbeddingArgs(const char* L, const Tensor* it, int32_t B) {
    if (B <= 0) {
        setError(std::string(L) + ": B must be positive");
    }
    needElems(L, "indices", it, B);
    if (it->dtype != Dtype::INT32 && it->dtype != Dtype::FP32) {
        setError(std::string(L) + ": indices must be INT32 storage or FP32 values");
    }
}

Tensor buildEmbeddingDeviceIdx(const Tensor& it, int32_t B, int32_t V, brotensor::Device dev) {
    std::vector<int32_t> idx(static_cast<size_t>(B));
    auto host = it.to(brotensor::Device::CPU);
    if (it.dtype == Dtype::INT32) {
        std::memcpy(idx.data(), host.host_raw(), idx.size() * sizeof(int32_t));
    } else {
        const float* f = host.host_f32();
        for (int32_t i = 0; i < B; ++i) idx[i] = static_cast<int32_t>(f[i]);
    }
    for (int32_t i = 0; i < B; ++i) {
        if (idx[i] < 0 || idx[i] >= V) {
            throw std::runtime_error("index " + std::to_string(idx[i]) + " at " + std::to_string(i) +
                                     " is outside the table's " + std::to_string(V) + " rows");
        }
    }
    return Tensor::from_raw_bytes_on(dev, idx.data(), B, 1, Dtype::INT32, idx.size() * sizeof(int32_t));
}

std::vector<const Tensor*> asConst(const std::vector<Tensor*>& v) {
    return std::vector<const Tensor*>(v.begin(), v.end());
}

void needOneDtype(const char* L, const std::vector<Tensor*>& parts, const Tensor* ref) {
    for (const Tensor* p : parts) {
        needSameDtype(L, "every part", p, ref);
    }
}

void needFp32Out(const char* L, const Tensor* y) {
    if (y->dtype != Dtype::FP32) {
        setError(std::string(L) + ": Y must be FP32");
    }
}

std::vector<int> readChannelCounts(Value v, const char* L) {
    ev::TypedArrayInfo ta = ev::typedArrayInfo(v);
    if (ta.data && ta.elementKind == ev::elements::Int32) {
        const int32_t* p = reinterpret_cast<const int32_t*>(ta.data);
        return std::vector<int>(p, p + ta.elementCount);
    }
    if (!ev::isObject(v) || ev::isTypedArray(v) || ev::isFunction(v)) {
        ev::throwTypeError(std::string(L) + ": C_per_part must be an array of ints");
    }
    ev::Persistent arr(v);
    Value lenV = ev::getProperty(arr.get(), "length");
    if (!ev::isNumber(lenV)) {
        ev::throwTypeError(std::string(L) + ": C_per_part must be an array of ints");
    }
    double lenD = ev::toDouble(lenV);
    if (!std::isfinite(lenD) || lenD < 0.0 || lenD > 4294967295.0) {
        ev::throwRangeError(std::string(L) + ": invalid C_per_part length");
    }
    uint32_t n = static_cast<uint32_t>(lenD);
    std::vector<int> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        out.push_back(toI32Trunc(ev::getElement(arr.get(), i)));
    }
    return out;
}

// ---- layernorm / norm / rope / modulate ------------------------------------

Value nnLayernormForward(GpuTensorHandle* x, GpuTensorHandle* gamma, GpuTensorHandle* beta,
                         GpuTensorHandle* y, GpuTensorHandle* xhat, std::optional<Value> epsV) {
    const char* L = "layernormForward";
    Tensor* xt = &x->tensor;
    Tensor* gt = &gamma->tensor;
    Tensor* bt = &beta->tensor;
    Tensor* yt = &y->tensor;
    Tensor* xht = &xhat->tensor;
    needPair(L, "gamma", gt, xt);
    needPair(L, "beta", bt, xt);
    const double eps = epsV ? optNum(*epsV, 0.00001) : 0.00001;
    float mean = 0.f, rstd = 0.f;
    BROTENSOR_API_TRY
        brotensor::layernorm_forward(*xt, *gt, *bt, *yt, *xht, mean, rstd, static_cast<float>(eps));
    BROTENSOR_API_CATCH(L)
    ev::ObjectBuilder res;
    res.set("mean", static_cast<double>(mean));
    res.set("rstd", static_cast<double>(rstd));
    return res.build();
}

void nnLayernormBackward(GpuTensorHandle* dY, GpuTensorHandle* xhat, GpuTensorHandle* gamma,
                         double rstd, GpuTensorHandle* dX, GpuTensorHandle* dGamma, GpuTensorHandle* dBeta) {
    const char* L = "layernormBackward";
    Tensor* dyt = &dY->tensor;
    Tensor* xht = &xhat->tensor;
    Tensor* gt = &gamma->tensor;
    Tensor* dxt = &dX->tensor;
    Tensor* dgt = &dGamma->tensor;
    Tensor* dbt = &dBeta->tensor;
    needPair(L, "xhat", xht, dyt);
    needPair(L, "gamma", gt, dyt);
    needElems(L, "dGamma", dgt, dyt->size());
    needElems(L, "dBeta", dbt, dyt->size());
    needSameDtype(L, "dGamma", dgt, dyt);
    needSameDtype(L, "dBeta", dbt, dyt);
    BROTENSOR_API_TRY
        brotensor::layernorm_backward(*dyt, *xht, *gt, static_cast<float>(rstd), *dxt, *dgt, *dbt);
    BROTENSOR_API_CATCH(L)
}

void nnLayernormForwardInferenceBatched(GpuTensorHandle* X_RD, Value gammaV, Value betaV,
                                        GpuTensorHandle* Y_RD, std::optional<Value> epsV) {
    const char* L = "layernormForwardInferenceBatched";
    Tensor* xt = &X_RD->tensor;
    Tensor* gt = optionalTensor(gammaV, L, "gamma");
    Tensor* bt = optionalTensor(betaV, L, "beta");
    Tensor* yt = &Y_RD->tensor;
    if (gt) {
        needElems(L, "gamma", gt, xt->cols);
        needSameDtype(L, "gamma", gt, xt);
    }
    if (bt) {
        needElems(L, "beta", bt, xt->cols);
        needSameDtype(L, "beta", bt, xt);
    }
    const double eps = epsV ? optNum(*epsV, 0.00001) : 0.00001;
    Tensor emptyGamma;
    const Tensor& gRef = gt ? *gt : emptyGamma;
    BROTENSOR_API_TRY
        if (bt) brotensor::layernorm_forward_inference_batched(*xt, gRef, *bt, *yt, static_cast<float>(eps));
        else brotensor::layernorm_forward_inference_batched(*xt, gRef, *yt, static_cast<float>(eps));
    BROTENSOR_API_CATCH(L)
}

void nnLayernormForwardInferenceBatchedFp16(GpuTensorHandle* X_RD, Value gammaV, Value betaV,
                                            GpuTensorHandle* Y_RD, std::optional<Value> epsV) {
    const char* L = "layernormForwardInferenceBatchedFp16";
    Tensor* xt = &X_RD->tensor;
    Tensor* gt = optionalTensor(gammaV, L, "gamma");
    Tensor* bt = optionalTensor(betaV, L, "beta");
    Tensor* yt = &Y_RD->tensor;
    if (gt) {
        needElems(L, "gamma", gt, xt->cols);
        needSameDtype(L, "gamma", gt, xt);
    }
    if (bt) {
        needElems(L, "beta", bt, xt->cols);
        needSameDtype(L, "beta", bt, xt);
    }
    const double eps = epsV ? optNum(*epsV, 0.00001) : 0.00001;
    Tensor emptyGamma;
    const Tensor& gRef = gt ? *gt : emptyGamma;
    BROTENSOR_API_TRY
        if (bt) brotensor::layernorm_forward_inference_batched_fp16(*xt, gRef, *bt, *yt, static_cast<float>(eps));
        else brotensor::layernorm_forward_inference_batched_fp16(*xt, gRef, *yt, static_cast<float>(eps));
    BROTENSOR_API_CATCH(L)
}

void nnRmsNormForward(GpuTensorHandle* X, Value gammaV, double eps, GpuTensorHandle* Y) {
    const char* L = "rmsNormForward";
    Tensor* xt = &X->tensor;
    Tensor* gt = optionalTensor(gammaV, L, "gamma");
    if (gt) {
        needElems(L, "gamma", gt, xt->cols);
        if (gt->dtype != Dtype::FP32) needSameDtype(L, "gamma", gt, xt);
    }
    Tensor emptyGamma;
    const Tensor& gRef = gt ? *gt : emptyGamma;
    BROTENSOR_API_TRY
        brotensor::rms_norm_forward(*xt, gRef, static_cast<float>(eps), Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRmsNormBackward(GpuTensorHandle* X, GpuTensorHandle* gamma, GpuTensorHandle* dY,
                       double eps, GpuTensorHandle* dX, GpuTensorHandle* dGamma) {
    const char* L = "rmsNormBackward";
    Tensor* xt = &X->tensor;
    Tensor* gt = &gamma->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dgt = &dGamma->tensor;
    needElems(L, "gamma", gt, xt->cols);
    needSameDtype(L, "gamma", gt, xt);
    needPair(L, "dY", dyt, xt);
    needElems(L, "dGamma", dgt, xt->cols);
    needSameDtype(L, "dGamma", dgt, xt);
    BROTENSOR_API_TRY
        brotensor::rms_norm_backward(*xt, *gt, *dyt, static_cast<float>(eps), dX->tensor, *dgt);
    BROTENSOR_API_CATCH(L)
}

void nnGroupNormForward(GpuTensorHandle* X, GpuTensorHandle* gamma, GpuTensorHandle* beta,
                        int32_t N, int32_t C, int32_t H, int32_t W, int32_t numGroups,
                        double eps, GpuTensorHandle* Y) {
    const char* L = "groupNormForward";
    Tensor* xt = &X->tensor;
    Tensor* gt = &gamma->tensor;
    Tensor* bt = &beta->tensor;
    needPositive(L, {numGroups});
    needNonNegative(L, {N, C, H, W});
    if (C % numGroups != 0) setError("groupNormForward: numGroups must divide C");
    needElems(L, "X", xt, elems({N, C, H, W}));
    needElems(L, "gamma", gt, C);
    needElems(L, "beta", bt, C);
    needSameDtype(L, "gamma", gt, xt);
    needSameDtype(L, "beta", bt, xt);
    BROTENSOR_API_TRY
        brotensor::group_norm_forward(*xt, *gt, *bt, N, C, H, W, numGroups, static_cast<float>(eps), Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnGroupNormBackward(GpuTensorHandle* X, GpuTensorHandle* gamma, GpuTensorHandle* dY,
                         int32_t N, int32_t C, int32_t H, int32_t W, int32_t numGroups,
                         double eps, GpuTensorHandle* dX, GpuTensorHandle* dGamma, GpuTensorHandle* dBeta) {
    const char* L = "groupNormBackward";
    Tensor* xt = &X->tensor;
    Tensor* gt = &gamma->tensor;
    Tensor* dyt = &dY->tensor;
    Tensor* dgt = &dGamma->tensor;
    Tensor* dbt = &dBeta->tensor;
    needPositive(L, {numGroups});
    needNonNegative(L, {N, C, H, W});
    if (C % numGroups != 0) setError("groupNormBackward: numGroups must divide C");
    const int64_t n = elems({N, C, H, W});
    needElems(L, "X", xt, n);
    needElems(L, "dY", dyt, n);
    needSameDtype(L, "dY", dyt, xt);
    for (const Tensor* t : {gt, dgt, dbt}) {
        needElems(L, "gamma/dGamma/dBeta", t, C);
        needSameDtype(L, "gamma/dGamma/dBeta", t, xt);
    }
    BROTENSOR_API_TRY
        brotensor::group_norm_backward(*xt, *gt, *dyt, N, C, H, W, numGroups, static_cast<float>(eps),
                                       dX->tensor, *dgt, *dbt);
    BROTENSOR_API_CATCH(L)
}

void nnRopeForward(GpuTensorHandle* X, int32_t headDim, int32_t numHeads, int32_t seqOffset,
                   double thetaBase, GpuTensorHandle* Y) {
    const char* L = "ropeForward";
    needRopeInput(L, &X->tensor, headDim, numHeads);
    BROTENSOR_API_TRY
        brotensor::rope_forward(X->tensor, headDim, numHeads, seqOffset, static_cast<float>(thetaBase), Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRopeBackward(GpuTensorHandle* dY, int32_t headDim, int32_t numHeads, int32_t seqOffset,
                    double thetaBase, GpuTensorHandle* dX) {
    const char* L = "ropeBackward";
    needRopeInput(L, &dY->tensor, headDim, numHeads);
    BROTENSOR_API_TRY
        brotensor::rope_backward(dY->tensor, headDim, numHeads, seqOffset, static_cast<float>(thetaBase), dX->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRopeApply(GpuTensorHandle* X, GpuTensorHandle* cosTbl, GpuTensorHandle* sinTbl,
                 int32_t headDim, int32_t numHeads, GpuTensorHandle* Y) {
    const char* L = "ropeApply";
    needRopeInput(L, &X->tensor, headDim, numHeads);
    needRopeTables(L, &X->tensor, &cosTbl->tensor, &sinTbl->tensor, headDim);
    BROTENSOR_API_TRY
        brotensor::rope_apply(X->tensor, cosTbl->tensor, sinTbl->tensor, headDim, numHeads, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRopeApplyBackward(GpuTensorHandle* dY, GpuTensorHandle* cosTbl, GpuTensorHandle* sinTbl,
                         int32_t headDim, int32_t numHeads, GpuTensorHandle* dX) {
    const char* L = "ropeApplyBackward";
    needRopeInput(L, &dY->tensor, headDim, numHeads);
    needRopeTables(L, &dY->tensor, &cosTbl->tensor, &sinTbl->tensor, headDim);
    BROTENSOR_API_TRY
        brotensor::rope_apply_backward(dY->tensor, cosTbl->tensor, sinTbl->tensor, headDim, numHeads, dX->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnModulate(GpuTensorHandle* X, GpuTensorHandle* scale, GpuTensorHandle* shift, GpuTensorHandle* Y) {
    const char* L = "modulate";
    Tensor* xt = &X->tensor;
    Tensor* st = &scale->tensor;
    Tensor* sht = &shift->tensor;
    needElems(L, "scale", st, xt->cols);
    needElems(L, "shift", sht, xt->cols);
    needSameDtype(L, "scale", st, xt);
    needSameDtype(L, "shift", sht, xt);
    BROTENSOR_API_TRY
        brotensor::modulate(*xt, *st, *sht, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnBroadcastMul(GpuTensorHandle* X, GpuTensorHandle* v, GpuTensorHandle* Y) {
    const char* L = "broadcastMul";
    Tensor* xt = &X->tensor;
    Tensor* vt = &v->tensor;
    needElems(L, "v", vt, xt->cols);
    needSameDtype(L, "v", vt, xt);
    BROTENSOR_API_TRY
        brotensor::broadcast_mul(*xt, *vt, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnAttentionTokenMoments(GpuTensorHandle* Attn, int32_t h_lat, int32_t w_lat,
                             GpuTensorHandle* mass, GpuTensorHandle* centroid) {
    const char* L = "attentionTokenMoments";
    needPositive(L, {h_lat, w_lat});
    if (static_cast<int64_t>(Attn->tensor.rows) != static_cast<int64_t>(h_lat) * w_lat) {
        setError("attentionTokenMoments: Attn.rows must equal h_lat*w_lat");
    }
    BROTENSOR_API_TRY
        brotensor::attention_token_moments(Attn->tensor, h_lat, w_lat, mass->tensor, centroid->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnBuildSlotMask(GpuTensorHandle* x, int32_t offset, int32_t K, int32_t stride, GpuTensorHandle* mask) {
    const char* L = "buildSlotMask";
    Tensor* xt = &x->tensor;
    needNonNegative(L, {offset, K, stride});
    if (K > 0) {
        needElems(L, "x", xt, static_cast<int64_t>(offset) + static_cast<int64_t>(K - 1) * stride + 1);
    }
    if (xt->dtype != Dtype::FP32) setError("buildSlotMask: x must be FP32");
    BROTENSOR_API_TRY
        brotensor::build_slot_mask(*xt, offset, K, stride, mask->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnBuildCausalMaskRow(int32_t L_, int32_t q, GpuTensorHandle* mask) {
    needNonNegative("buildCausalMaskRow", {L_});
    BROTENSOR_API_TRY
        brotensor::build_causal_mask_row(L_, q, mask->tensor);
    BROTENSOR_API_CATCH("buildCausalMaskRow")
}

// ---- decode attention / kv cache / embedding / optimisers ------------------

void nnFlashAttentionDecode(GpuTensorHandle* Q, GpuTensorHandle* K_cache, GpuTensorHandle* V_cache,
                            Value validLenV, Value numHeadsV, GpuTensorHandle* O,
                            std::optional<Value> numKvHeadsV, std::optional<Value> attnSoftcapV,
                            std::optional<Value> windowV) {
    const char* L = "flashAttentionDecode";
    const int32_t validLen = reqInt(validLenV, L, "validLen");
    const int32_t numHeads = reqInt(numHeadsV, L, "numHeads");
    Tensor* qt = &Q->tensor;
    Tensor* kt = &K_cache->tensor;
    Tensor* vt = &V_cache->tensor;
    const int32_t numKvHeads = numKvHeadsV ? optInt(*numKvHeadsV, 0) : 0;
    const int32_t kvHeads = (numKvHeads > 0) ? numKvHeads : numHeads;
    const double attnSoftcap = attnSoftcapV ? optNum(*attnSoftcapV, 0.0) : 0.0;
    const int32_t window = windowV ? optInt(*windowV, 0) : 0;
    needDecodeShapes(L, qt, kt, vt, numHeads, kvHeads);
    if (validLen < qt->rows || validLen > kt->rows) {
        setError("flashAttentionDecode: validLen must lie in [Q.rows, K_cache.rows]");
    }
    BROTENSOR_API_TRY
        brotensor::flash_attention_decode(*qt, *kt, *vt, validLen, numHeads, kvHeads,
                                          O->tensor, static_cast<float>(attnSoftcap), window);
    BROTENSOR_API_CATCH(L)
}

void nnFlashAttentionDecodeMasked(GpuTensorHandle* Q, GpuTensorHandle* K_cache, GpuTensorHandle* V_cache,
                                  GpuTensorHandle* dMask, Value numHeadsV, GpuTensorHandle* O,
                                  std::optional<Value> numKvHeadsV, std::optional<Value> attnSoftcapV,
                                  std::optional<Value> windowV) {
    const char* L = "flashAttentionDecodeMasked";
    const int32_t numHeads = reqInt(numHeadsV, L, "numHeads");
    Tensor* qt = &Q->tensor;
    Tensor* kt = &K_cache->tensor;
    Tensor* vt = &V_cache->tensor;
    Tensor* mt = &dMask->tensor;
    const int32_t numKvHeads = numKvHeadsV ? optInt(*numKvHeadsV, 0) : 0;
    const int32_t kvHeads = (numKvHeads > 0) ? numKvHeads : numHeads;
    const double attnSoftcap = attnSoftcapV ? optNum(*attnSoftcapV, 0.0) : 0.0;
    const int32_t window = windowV ? optInt(*windowV, 0) : 0;
    needDecodeShapes(L, qt, kt, vt, numHeads, kvHeads);
    if (qt->rows != 1) setError("flashAttentionDecodeMasked: Q must be a single row");
    needMask(L, mt, kt->rows);
    BROTENSOR_API_TRY
        brotensor::flash_attention_decode_masked(*qt, *kt, *vt, static_cast<const float*>(mt->data),
                                                 numHeads, kvHeads, O->tensor,
                                                 static_cast<float>(attnSoftcap), window);
    BROTENSOR_API_CATCH(L)
}

void nnKvCacheAppend(GpuTensorHandle* K_new, GpuTensorHandle* V_new, int32_t curLen,
                     GpuTensorHandle* K_cache, GpuTensorHandle* V_cache) {
    const char* L = "kvCacheAppend";
    Tensor* knt = &K_new->tensor;
    Tensor* vnt = &V_new->tensor;
    Tensor* kct = &K_cache->tensor;
    Tensor* vct = &V_cache->tensor;
    needNonNegative(L, {curLen});
    if (vnt->rows != knt->rows || vnt->cols != knt->cols || kct->cols != knt->cols || vct->cols != knt->cols) {
        setError("kvCacheAppend: K_new/V_new/K_cache/V_cache must share a column count, K_new and V_new a shape");
    }
    const int64_t end = static_cast<int64_t>(curLen) + knt->rows;
    if (end > kct->rows || end > vct->rows) {
        setError("kvCacheAppend: curLen + K_new.rows exceeds the cache's rows");
    }
    for (const Tensor* t : {vnt, kct, vct}) {
        needSameDtype(L, "every operand", t, knt);
    }
    BROTENSOR_API_TRY
        brotensor::kv_cache_append(*knt, *vnt, curLen, *kct, *vct);
    BROTENSOR_API_CATCH(L)
}

void nnEmbeddingLookupForward(GpuTensorHandle* table, GpuTensorHandle* idxAsInt32, int32_t B,
                              GpuTensorHandle* out) {
    const char* L = "embeddingLookupForward";
    Tensor* tt = &table->tensor;
    Tensor* it = &idxAsInt32->tensor;
    validateEmbeddingArgs(L, it, B);
    BROTENSOR_API_TRY
        Tensor idx = buildEmbeddingDeviceIdx(*it, B, tt->rows, tt->device);
        brotensor::embedding_lookup_forward(*tt, static_cast<const int32_t*>(idx.data), B, out->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnEmbeddingLookupBackward(GpuTensorHandle* dOut, GpuTensorHandle* idxAsInt32, int32_t B,
                               GpuTensorHandle* dTable) {
    const char* L = "embeddingLookupBackward";
    Tensor* dot = &dOut->tensor;
    Tensor* it = &idxAsInt32->tensor;
    Tensor* dtt = &dTable->tensor;
    validateEmbeddingArgs(L, it, B);
    needElems(L, "dOut", dot, elems({B, dtt->cols}));
    needSameDtype(L, "dOut", dot, dtt);
    BROTENSOR_API_TRY
        Tensor idx = buildEmbeddingDeviceIdx(*it, B, dtt->rows, dtt->device);
        brotensor::embedding_lookup_backward(*dot, static_cast<const int32_t*>(idx.data), B, *dtt);
    BROTENSOR_API_CATCH(L)
}

void nnSgdStep(GpuTensorHandle* param, GpuTensorHandle* grad, GpuTensorHandle* velocity,
               double lr, double momentum) {
    const char* L = "sgdStep";
    Tensor* pt = &param->tensor;
    Tensor* gt = &grad->tensor;
    Tensor* vt = &velocity->tensor;
    needPair(L, "grad", gt, pt);
    needPair(L, "velocity", vt, pt);
    if (pt->dtype != Dtype::FP32) setError("sgdStep: tensors must be FP32");
    BROTENSOR_API_TRY
        brotensor::sgd_step(*pt, *gt, *vt, static_cast<float>(lr), static_cast<float>(momentum));
    BROTENSOR_API_CATCH(L)
}

void nnAdamStep(GpuTensorHandle* param, GpuTensorHandle* grad, GpuTensorHandle* m, GpuTensorHandle* v,
                double lr, double beta1, double beta2, double eps, int32_t step) {
    const char* L = "adamStep";
    Tensor* pt = &param->tensor;
    Tensor* gt = &grad->tensor;
    Tensor* mt = &m->tensor;
    Tensor* vt = &v->tensor;
    needPair(L, "grad", gt, pt);
    needPair(L, "m", mt, pt);
    needPair(L, "v", vt, pt);
    if (step < 1) setError("adamStep: step is the 1-based bias-correction counter");
    if (pt->dtype != Dtype::FP32) setError("adamStep: tensors must be FP32");
    BROTENSOR_API_TRY
        brotensor::adam_step(*pt, *gt, *mt, *vt, static_cast<float>(lr), static_cast<float>(beta1),
                             static_cast<float>(beta2), static_cast<float>(eps), step);
    BROTENSOR_API_CATCH(L)
}

// ---- cast / pool / losses / concat / RNG -----------------------------------

void nnCast(GpuTensorHandle* src, GpuTensorHandle* dst, std::optional<Value> outDtype) {
    Dtype dt = outDtype ? parseDtypeValue(*outDtype, Dtype::FP32, "cast") : Dtype::FP32;
    BROTENSOR_API_TRY
        brotensor::cast(src->tensor, dst->tensor, dt);
    BROTENSOR_API_CATCH("cast")
}

void nnMaskedMeanPoolForward(GpuTensorHandle* X, ev::Nullable<GpuTensorHandle> mask, GpuTensorHandle* y) {
    const char* L = "maskedMeanPoolForward";
    Tensor* mt = mask.ptr ? &mask.ptr->tensor : nullptr;
    needMask(L, mt, X->tensor.rows);
    BROTENSOR_API_TRY
        brotensor::masked_mean_pool_forward(X->tensor, maskPtr(mt), y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnMaskedMeanPoolBackward(GpuTensorHandle* dY, ev::Nullable<GpuTensorHandle> mask, Value KV,
                              GpuTensorHandle* dX) {
    const char* L = "maskedMeanPoolBackward";
    const int32_t K = reqInt(KV, L, "K");
    Tensor* mt = mask.ptr ? &mask.ptr->tensor : nullptr;
    needNonNegative(L, {K});
    needMask(L, mt, K);
    BROTENSOR_API_TRY
        brotensor::masked_mean_pool_backward(dY->tensor, maskPtr(mt), K, dX->tensor);
    BROTENSOR_API_CATCH(L)
}

double nnSoftmaxXentFused(GpuTensorHandle* logits, GpuTensorHandle* target,
                          ev::Nullable<GpuTensorHandle> mask, GpuTensorHandle* probs,
                          GpuTensorHandle* dLogits) {
    const char* L = "softmaxXentFused";
    Tensor* lt = &logits->tensor;
    Tensor* tt = &target->tensor;
    Tensor* mt = mask.ptr ? &mask.ptr->tensor : nullptr;
    needPair(L, "target", tt, lt);
    needMask(L, mt, lt->size());
    BROTENSOR_API_TRY
        return brotensor::softmax_xent_fused(*lt, *tt, maskPtr(mt), probs->tensor, dLogits->tensor);
    BROTENSOR_API_CATCH(L)
    return 0.0;
}

void nnSoftmaxXentFusedBatched(GpuTensorHandle* logits_BL, GpuTensorHandle* target_BL,
                               ev::Nullable<GpuTensorHandle> mask, GpuTensorHandle* headOffsets,
                               Value nHeadsV, GpuTensorHandle* probs_BL, GpuTensorHandle* dLogits_BL,
                               GpuTensorHandle* lossPerSample) {
    const char* L = "softmaxXentFusedBatched";
    const int32_t nHeads = reqInt(nHeadsV, L, "nHeads");
    Tensor* lt = &logits_BL->tensor;
    Tensor* mt = mask.ptr ? &mask.ptr->tensor : nullptr;
    Tensor* ht = &headOffsets->tensor;
    needPair(L, "target_BL", &target_BL->tensor, lt);
    needMask(L, mt, lt->size());
    needPositive(L, {nHeads});
    if (ht->dtype != Dtype::INT32) setError("softmaxXentFusedBatched: headOffsets must be INT32 storage");
    needElems(L, "headOffsets", ht, static_cast<int64_t>(nHeads) + 1);
    BROTENSOR_API_TRY
        auto host = ht->to(brotensor::Device::CPU);
        const auto* off = static_cast<const int32_t*>(host.host_raw());
        for (int32_t h = 0; h <= nHeads; ++h) {
            if (off[h] < 0 || off[h] > lt->cols || (h > 0 && off[h] < off[h - 1])) {
                throw std::runtime_error("headOffsets must be non-decreasing within [0, logits.cols]");
            }
        }
        brotensor::softmax_xent_fused_batched(*lt, target_BL->tensor, maskPtr(mt),
                                              static_cast<const int*>(ht->data), nHeads,
                                              probs_BL->tensor, dLogits_BL->tensor, lossPerSample->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnConcatRows(Value partsVal, GpuTensorHandle* out) {
    const char* L = "concatRows";
    std::vector<Tensor*> parts;
    readTensorArrayVal(partsVal, parts, L);
    if (!parts.empty()) needOneDtype(L, parts, parts[0]);
    BROTENSOR_API_TRY
        brotensor::concat_rows(asConst(parts), out->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnSplitRows(GpuTensorHandle* in, Value partsVal) {
    const char* L = "splitRows";
    std::vector<Tensor*> parts;
    readTensorArrayVal(partsVal, parts, L);
    const Tensor* it = &in->tensor;
    needOneDtype(L, parts, it);
    int64_t total = 0;
    for (const Tensor* p : parts) total += p->size();
    if (total > static_cast<int64_t>(it->size())) {
        setError("splitRows: the parts hold " + std::to_string(total) + " elements, in has " + std::to_string(it->size()));
    }
    BROTENSOR_API_TRY
        brotensor::split_rows(*it, parts);
    BROTENSOR_API_CATCH(L)
}

void nnConcatBatchedRows(Value partsVal, GpuTensorHandle* out) {
    const char* L = "concatBatchedRows";
    std::vector<Tensor*> parts;
    readTensorArrayVal(partsVal, parts, L);
    if (!parts.empty()) {
        needOneDtype(L, parts, parts[0]);
        for (const Tensor* p : parts) {
            if (p->rows != parts[0]->rows) {
                setError("concatBatchedRows: every part must have the same row count");
            }
        }
    }
    BROTENSOR_API_TRY
        brotensor::concat_batched_rows(asConst(parts), out->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnConcatNchwChannels(Value partsVal, int32_t N, int32_t H, int32_t W,
                          Value cPerPartVal, GpuTensorHandle* out) {
    const char* L = "concatNchwChannels";
    const std::vector<int> channels = readChannelCounts(cPerPartVal, L);
    std::vector<Tensor*> parts;
    readTensorArrayVal(partsVal, parts, L);
    BROTENSOR_API_TRY
        brotensor::concat_nchw_channels(asConst(parts), N, H, W, channels, out->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnConcatNchwChannelsBackward(GpuTensorHandle* dY, int32_t N, int32_t H, int32_t W,
                                  Value cPerPartVal, Value partsVal) {
    const char* L = "concatNchwChannelsBackward";
    const std::vector<int> channels = readChannelCounts(cPerPartVal, L);
    std::vector<Tensor*> parts;
    readTensorArrayVal(partsVal, parts, L);
    BROTENSOR_API_TRY
        brotensor::concat_nchw_channels_backward(dY->tensor, N, H, W, channels, parts);
    BROTENSOR_API_CATCH(L)
}

void nnRandUniform(Value keyV, Value counterV, GpuTensorHandle* Y) {
    const char* L = "randUniform";
    uint64_t key = readSeedValue(keyV, 0, L);
    uint64_t counter = readSeedValue(counterV, 0, L);
    needFp32Out(L, &Y->tensor);
    BROTENSOR_API_TRY
        brotensor::rand_uniform(key, counter, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRandn(Value keyV, Value counterV, GpuTensorHandle* Y) {
    const char* L = "randn";
    uint64_t key = readSeedValue(keyV, 0, L);
    uint64_t counter = readSeedValue(counterV, 0, L);
    needFp32Out(L, &Y->tensor);
    BROTENSOR_API_TRY
        brotensor::randn(key, counter, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRandBernoulli(double p, Value keyV, Value counterV, GpuTensorHandle* Y) {
    const char* L = "randBernoulli";
    uint64_t key = readSeedValue(keyV, 0, L);
    uint64_t counter = readSeedValue(counterV, 0, L);
    needFp32Out(L, &Y->tensor);
    BROTENSOR_API_TRY
        brotensor::rand_bernoulli(static_cast<float>(p), key, counter, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

void nnRandnTruncated(double lo, double hi, Value keyV, Value counterV, GpuTensorHandle* Y) {
    const char* L = "randnTruncated";
    uint64_t key = readSeedValue(keyV, 0, L);
    uint64_t counter = readSeedValue(counterV, 0, L);
    needFp32Out(L, &Y->tensor);
    BROTENSOR_API_TRY
        brotensor::randn_truncated(static_cast<float>(lo), static_cast<float>(hi), key, counter, Y->tensor);
    BROTENSOR_API_CATCH(L)
}

double nnXavierInit(GpuTensorHandle* W, Value stateV) {
    uint64_t state = readSeedValue(stateV, 0, "xavierInit");
    BROTENSOR_API_TRY
        brotensor::xavier_init(W->tensor, state);
    BROTENSOR_API_CATCH("xavierInit")
    return static_cast<double>(state);
}

} // namespace

void installTensorNn(bronze::Value ns) {
    ev::bindNamespace(ns, "bro.tensor")
        .fn<&nnLayernormForward>("layernormForward")
        .requiredFn<&nnLayernormBackward>("layernormBackward")
        .fn<&nnLayernormForwardInferenceBatched>("layernormForwardInferenceBatched")
        .fn<&nnLayernormForwardInferenceBatchedFp16>("layernormForwardInferenceBatchedFp16")
        .requiredFn<&nnRmsNormForward>("rmsNormForward")
        .requiredFn<&nnRmsNormBackward>("rmsNormBackward")
        .requiredFn<&nnGroupNormForward>("groupNormForward")
        .requiredFn<&nnGroupNormBackward>("groupNormBackward")
        .requiredFn<&nnRopeForward>("ropeForward")
        .requiredFn<&nnRopeBackward>("ropeBackward")
        .requiredFn<&nnRopeApply>("ropeApply")
        .requiredFn<&nnRopeApplyBackward>("ropeApplyBackward")
        .requiredFn<&nnModulate>("modulate")
        .requiredFn<&nnBroadcastMul>("broadcastMul")
        .requiredFn<&nnAttentionTokenMoments>("attentionTokenMoments")
        .requiredFn<&nnBuildSlotMask>("buildSlotMask")
        .requiredFn<&nnBuildCausalMaskRow>("buildCausalMaskRow")
        .fn<&nnFlashAttentionDecode>("flashAttentionDecode")
        .fn<&nnFlashAttentionDecodeMasked>("flashAttentionDecodeMasked")
        .requiredFn<&nnKvCacheAppend>("kvCacheAppend")
        .requiredFn<&nnEmbeddingLookupForward>("embeddingLookupForward")
        .requiredFn<&nnEmbeddingLookupBackward>("embeddingLookupBackward")
        .requiredFn<&nnSgdStep>("sgdStep")
        .requiredFn<&nnAdamStep>("adamStep")
        .fn<&nnCast>("cast")
        .fn<&nnMaskedMeanPoolForward>("maskedMeanPoolForward")
        .fn<&nnMaskedMeanPoolBackward>("maskedMeanPoolBackward")
        .fn<&nnSoftmaxXentFused>("softmaxXentFused")
        .fn<&nnSoftmaxXentFusedBatched>("softmaxXentFusedBatched")
        .requiredFn<&nnConcatRows>("concatRows")
        .requiredFn<&nnSplitRows>("splitRows")
        .requiredFn<&nnConcatBatchedRows>("concatBatchedRows")
        .requiredFn<&nnConcatNchwChannels>("concatNchwChannels")
        .requiredFn<&nnConcatNchwChannelsBackward>("concatNchwChannelsBackward")
        .requiredFn<&nnRandUniform>("randUniform")
        .requiredFn<&nnRandn>("randn")
        .requiredFn<&nnRandBernoulli>("randBernoulli")
        .requiredFn<&nnRandnTruncated>("randnTruncated")
        .requiredFn<&nnXavierInit>("xavierInit");
}

} // namespace brotensor::api
