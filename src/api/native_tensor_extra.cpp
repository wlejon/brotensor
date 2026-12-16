// native_tensor_extra.cpp — elementwise, reduction, index, masked-diffusion
// and verified fused-backward trace JIT bindings for bro.tensor, plus
// GpuTensor.prototype.{uploadInt32, downloadInt32}.

#include "native_tensor_extra_util.h"
#include "api_internal.h"
#include <brotensor/trace_autodiff.h>
#include "../jit/trace_dag.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace brotensor::api::extra {

bool hostInt32(const char* label, const char* name, const brotensor::Tensor* t, int64_t n,
               std::vector<int32_t>& out) {
    needElems(label, name, t, n);
    out.clear();
    if (t->empty()) return true;
    brotensor::Tensor host;
    BROTENSOR_API_TRY
        host = t->to(brotensor::Device::CPU);
    BROTENSOR_API_CATCH(label)
    const auto count = static_cast<size_t>(host.size());
    out.resize(count);
    if (host.dtype == brotensor::Dtype::INT32) {
        std::memcpy(out.data(), host.host_raw(), count * sizeof(int32_t));
        return true;
    }
    if (host.dtype == brotensor::Dtype::FP32) {
        const float* f = host.host_f32();
        for (size_t i = 0; i < count; ++i) {
            const float v = f[i];
            if (!(v == std::floor(v)) || v < -2147483648.0f || v >= 2147483648.0f) {
                setError(std::string(label) + ": " + name + "[" + std::to_string(i) +
                         "] is not a whole number that fits INT32");
            }
            out[i] = static_cast<int32_t>(v);
        }
        return true;
    }
    setError(std::string(label) + ": " + name + " is " + dtypeToString(host.dtype) +
             ", expected int32 (or whole-number fp32)");
}

const brotensor::Tensor& int32Operand(const brotensor::Tensor& t, const std::vector<int32_t>& vals,
                                      brotensor::Tensor& scratch) {
    if (t.dtype == brotensor::Dtype::INT32) return t;
    scratch = brotensor::Tensor::from_raw_bytes_on(t.device, vals.data(), t.rows, t.cols,
                                                   brotensor::Dtype::INT32, vals.size() * sizeof(int32_t));
    return scratch;
}

bool needIndicesIn(const char* label, const char* name, const std::vector<int32_t>& vals, int64_t n,
                   int64_t lo, int64_t hi) {
    for (int64_t i = 0; i < n && i < static_cast<int64_t>(vals.size()); ++i) {
        const int64_t v = vals[static_cast<size_t>(i)];
        if (v < lo || v >= hi) {
            setError(std::string(label) + ": " + name + "[" + std::to_string(i) + "] = " + std::to_string(v) +
                     " is outside [" + std::to_string(lo) + ", " + std::to_string(hi) + ")");
        }
    }
    return true;
}

} // namespace brotensor::api::extra

namespace brotensor::api {

using namespace brotensor::api::extra;

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

inline void fp32Pair(const char* label, const Tensor* x, const char* xn, const Tensor* dY) {
    needDtype(label, xn, x, brotensor::Dtype::FP32);
    needDtype(label, "dY", dY, brotensor::Dtype::FP32);
    needSameSize(label, "dY", dY, x);
}

template <void (*Op)(const Tensor&, Tensor&)>
void defFp32UnaryFwd(ev::ObjectBuilder& b, const char* name, const char* xn, const char* yn) {
    b.def(name, 2, [name, xn, yn](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        Tensor* x = requireTensor(argAt(a, 0), name, xn);
        Tensor* y = requireTensor(argAt(a, 1), name, yn);
        needDtype(name, xn, x, brotensor::Dtype::FP32);
        BROTENSOR_API_TRY
            Op(*x, *y);
        BROTENSOR_API_CATCH(name)
        return ev::undefined();
    });
}

template <void (*Op)(const Tensor&, const Tensor&, Tensor&)>
void defFp32UnaryBwd(ev::ObjectBuilder& b, const char* name, const char* xn) {
    b.def(name, 3, [name, xn](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        Tensor* x = requireTensor(argAt(a, 0), name, xn);
        Tensor* dY = requireTensor(argAt(a, 1), name, "dY");
        Tensor* dX = requireTensor(argAt(a, 2), name, "dX");
        fp32Pair(name, x, xn, dY);
        BROTENSOR_API_TRY
            Op(*x, *dY, *dX);
        BROTENSOR_API_CATCH(name)
        return ev::undefined();
    });
}

// ---- jitBackward state & builder helpers -----------------------------------

struct JitTraceState {
    std::vector<int32_t> ops;
    std::vector<float> scalars;
    std::vector<int32_t> symInputs;

    int32_t addNode(int32_t opKind, int32_t arity, int32_t i0, int32_t i1, int32_t i2,
                    double sc1, double sc2) {
        const int32_t id = static_cast<int32_t>(ops.size() / 5);
        ops.push_back(opKind);
        ops.push_back(arity);
        ops.push_back(i0);
        ops.push_back(i1);
        ops.push_back(i2);
        scalars.push_back(static_cast<float>(sc1));
        scalars.push_back(static_cast<float>(sc2));
        return id;
    }
};

std::atomic<int32_t> g_next_jit_bwd_id{1};

bronze::Value makeJitBuilder(const std::shared_ptr<JitTraceState>& st) {
    ev::ObjectBuilder b;
    b.def("input", 0, [st](bronze::Value, std::span<const bronze::Value>) -> bronze::Value {
        const int32_t id = st->addNode(0, 0, -1, -1, -1, 0.0, 0.0);
        st->symInputs.push_back(id);
        return ev::fromDouble(id);
    });
    auto unary = [&b, st](const char* name, int32_t kind) {
        b.def(name, 1, [st, kind](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
            return ev::fromDouble(st->addNode(kind, 1, intArg(argAt(a, 0), -1), -1, -1, 0.0, 0.0));
        });
    };
    auto scalarOp = [&b, st](const char* name, int32_t kind, bool scalarFirst) {
        b.def(name, 2, [st, kind, scalarFirst](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
            const int32_t node = intArg(argAt(a, scalarFirst ? 1 : 0), -1);
            const double sc = numArg(argAt(a, scalarFirst ? 0 : 1), 0.0);
            return ev::fromDouble(st->addNode(kind, 1, node, -1, -1, sc, 0.0));
        });
    };
    auto binOrScalar = [&b, st](const char* name, int32_t binKind, int32_t rhsScKind, int32_t lhsScKind) {
        b.def(name, 2, [st, binKind, rhsScKind, lhsScKind](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
            bronze::Value av = argAt(a, 0);
            bronze::Value bv = argAt(a, 1);
            if (ev::isNumber(bv)) {
                return ev::fromDouble(st->addNode(rhsScKind, 1, intArg(av, -1), -1, -1, ev::toDouble(bv), 0.0));
            }
            if (lhsScKind >= 0 && ev::isNumber(av)) {
                return ev::fromDouble(st->addNode(lhsScKind, 1, intArg(bv, -1), -1, -1, ev::toDouble(av), 0.0));
            }
            return ev::fromDouble(st->addNode(binKind, 2, intArg(av, -1), intArg(bv, -1), -1, 0.0, 0.0));
        });
    };
    auto ternary = [&b, st](const char* name, int32_t kind) {
        b.def(name, 3, [st, kind](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
            return ev::fromDouble(st->addNode(kind, 3, intArg(argAt(a, 0), -1),
                                              intArg(argAt(a, 1), -1), intArg(argAt(a, 2), -1), 0.0, 0.0));
        });
    };

    binOrScalar("add", 1, 5, -1);
    binOrScalar("sub", 2, 6, 9);
    binOrScalar("mul", 3, 7, -1);
    binOrScalar("div", 4, 8, 10);
    scalarOp("addScalar", 5, false);
    scalarOp("subScalar", 6, false);
    scalarOp("mulScalar", 7, false);
    scalarOp("divScalar", 8, false);
    scalarOp("scalarSub", 9, true);
    scalarOp("scalarDiv", 10, true);
    ternary("fma", 11);
    unary("silu", 12);
    unary("gelu", 13);
    unary("relu", 14);
    ternary("modulate", 17);
    unary("tanh", 18);
    unary("sigmoid", 19);
    ternary("where", 21);
    b.def("clamp", 3, [st](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        return ev::fromDouble(st->addNode(22, 1, intArg(argAt(a, 0), -1), -1, -1,
                                          numArg(argAt(a, 1), 0.0), numArg(argAt(a, 2), 0.0)));
    });
    b.def("constVal", 1, [st](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        return ev::fromDouble(st->addNode(24, 0, -1, -1, -1, numArg(argAt(a, 0), 0.0), 0.0));
    });
    unary("neg", 25);
    unary("exp", 26);
    unary("log", 27);
    unary("sqrt", 28);
    unary("rsqrt", 29);
    unary("abs", 30);
    return b.build();
}

bronze::Value runJitBackward(bronze::Value, std::span<const bronze::Value> a) {
    constexpr const char* lb = "jitBackward";
    bronze::Value traceFn = argAt(a, 0);
    if (!ev::isFunction(traceFn)) {
        ev::throwTypeError("jitBackward(traceFn, opts): traceFn must be a function");
    }
    bronze::Value optsVal = argAt(a, 1);
    int32_t fnLen = 0;
    bronze::Value fnLenVal = ev::getProperty(traceFn, "length");
    if (ev::isNumber(fnLenVal)) fnLen = toInt32Js(ev::toDouble(fnLenVal));
    int32_t numInputs = fnLen > 0 ? fnLen : 1;
    int32_t rows = 16;
    int32_t cols = 64;
    if (ev::isObject(optsVal) && !ev::isFunction(optsVal)) {
        ev::Persistent opts(optsVal);
        bronze::Value ni = ev::getProperty(opts.get(), "numInputs");
        if (!ev::isUndefined(ni)) numInputs = intArg(ni, 1);
        rows = intArg(ev::getProperty(opts.get(), "rows"), 16);
        cols = intArg(ev::getProperty(opts.get(), "cols"), 64);
    }

    auto st = std::make_shared<JitTraceState>();
    for (int32_t i = 0; i < numInputs; ++i) {
        st->symInputs.push_back(st->addNode(0, 0, -1, -1, -1, 0.0, 0.0));
    }

    ev::Persistent fnP(traceFn);
    ev::Persistent builderP(makeJitBuilder(st));
    std::vector<bronze::Value> callArgs;
    callArgs.reserve(st->symInputs.size() + 1);
    for (int32_t id : st->symInputs) callArgs.push_back(ev::fromDouble(id));
    callArgs.push_back(builderP.get());

    ev::CallResult cr = ev::call(fnP.get(), builderP.get(), callArgs);
    if (cr.thrown) ev::throwValue(cr.value);

    const int32_t finalInputs = static_cast<int32_t>(st->symInputs.size());
    if (finalInputs < 1 || rows < 1 || cols < 1) {
        setError(std::string(lb) + ": numInputs, rows, and cols must be >= 1");
    }
    if (st->ops.empty() || (st->ops.size() % 5) != 0) {
        setError(std::string(lb) + ": invalid ops table");
    }

    auto compiled = std::make_shared<brotensor::jit::VerifiedBackwardTrace>();
    BROTENSOR_API_TRY
        static float dummy_buf[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const size_t nNodes = st->ops.size() / 5;
        brotensor::jit::TraceDAG fwd;
        for (size_t i = 0; i < nNodes; ++i) {
            const int32_t opCode = st->ops[i * 5 + 0];
            const int32_t arity = st->ops[i * 5 + 1];
            std::vector<int> ins;
            for (int32_t k = 0; k < arity && k < 3; ++k) {
                ins.push_back(st->ops[i * 5 + 2 + k]);
            }
            const auto kind = static_cast<brotensor::jit::TraceOpKind>(opCode);
            void* buf = (kind == brotensor::jit::TraceOpKind::Input) ? dummy_buf : nullptr;
            fwd.add_node(kind, ins, st->scalars[i * 2 + 0], buf, brotensor::default_device(),
                         brotensor::Dtype::FP32, rows, cols, st->scalars[i * 2 + 1]);
        }
        fwd.nodes().back().is_live_at_end = true;
        *compiled = brotensor::jit::build_verified_backward_trace(fwd);
    BROTENSOR_API_CATCH(lb)

    const int32_t handleId = g_next_jit_bwd_id.fetch_add(1, std::memory_order_relaxed);
    const auto& v = compiled->verification;
    ev::ObjectBuilder ver;
    ver.set("mirEquivProven", v.mirEquivProven);
    ver.set("spirvPtxEquivProven", v.spirvPtxEquivProven);
    ver.set("nanSafeProven", v.nanSafeProven);
    ver.set("allProven", v.all_proven());
    ver.set("forwardNodeCount", static_cast<int32_t>(v.forwardNodeCount));
    ver.set("rawBackwardNodeCount", static_cast<int32_t>(v.rawBackwardNodeCount));
    ver.set("loweredBackwardNodeCount", static_cast<int32_t>(v.loweredBackwardNodeCount));
    ver.set("unoptimizedMirInsts", static_cast<int32_t>(v.unoptimizedMirInsts));
    ver.set("optimizedMirInsts", static_cast<int32_t>(v.optimizedMirInsts));
    ver.set("spirvWordCount", static_cast<int32_t>(v.spirvWordCount));
    ver.set("ptxByteCount", static_cast<int32_t>(v.ptxByteCount));
    ev::Persistent verFrozen(ev::freeze(ver.build()));

    ev::Persistent fnObj(ev::makeFunction(
        [compiled](bronze::Value, std::span<const bronze::Value> args) -> bronze::Value {
            constexpr const char* rlb = "jitBackward.execute(primals, gradOut)";
            ev::Persistent primalsPin(argAt(args, 0));
            ev::Persistent gradOutPin(argAt(args, 1));
            ev::Persistent gradInsPin(argAt(args, 2));

            bool isArr = false;
            uint32_t arrLen = 0;
            if (toHandle(primalsPin.get()) == nullptr && ev::isObject(primalsPin.get())) {
                bronze::Value lenVal = ev::getProperty(primalsPin.get(), "length");
                if (ev::isNumber(lenVal)) {
                    isArr = true;
                    arrLen = static_cast<uint32_t>(std::max(0.0, ev::toDouble(lenVal)));
                }
            }
            const size_t nGiven = isArr ? arrLen : 1;
            if (nGiven < compiled->num_inputs) {
                ev::throwRangeError(std::string(rlb) + ": expected " +
                                    std::to_string(compiled->num_inputs) + " primal input(s)");
            }
            std::vector<Tensor> primals;
            std::vector<ev::Persistent> primalPins;
            primals.reserve(compiled->num_inputs);
            primalPins.reserve(compiled->num_inputs);
            for (size_t i = 0; i < compiled->num_inputs; ++i) {
                const std::string argName = "primals[" + std::to_string(i) + "]";
                bronze::Value pv = isArr ? ev::getElement(primalsPin.get(), static_cast<uint32_t>(i))
                                         : primalsPin.get();
                primalPins.emplace_back(pv);
                Tensor* t = requireTensor(primalPins.back().get(), rlb, argName.c_str());
                primals.push_back(Tensor::view(t->device, t->data, t->rows, t->cols, t->dtype));
            }
            Tensor* dY = requireTensor(gradOutPin.get(), rlb, "gradOut");
            bool hasOutArr = false;
            uint32_t outArrLen = 0;
            if (ev::isObject(gradInsPin.get())) {
                bronze::Value outLenVal = ev::getProperty(gradInsPin.get(), "length");
                if (ev::isNumber(outLenVal)) {
                    const double d = ev::toDouble(outLenVal);
                    if (std::isfinite(d) && d >= 0.0 && d <= 4294967295.0) {
                        hasOutArr = true;
                        outArrLen = static_cast<uint32_t>(d);
                    }
                }
            }

            ev::ArrayBuilder outs(compiled->num_inputs);
            for (size_t i = 0; i < compiled->num_inputs; ++i) {
                ev::Persistent dxPin(ev::undefined());
                Tensor* dxPtr = nullptr;
                if (hasOutArr && i < outArrLen) {
                    bronze::Value cand = ev::getElement(gradInsPin.get(), static_cast<uint32_t>(i));
                    dxPin = ev::Persistent(cand);
                    if (auto* h = toHandle(dxPin.get())) {
                        dxPtr = &h->tensor;
                    }
                }
                Tensor computedGrad;
                BROTENSOR_API_TRY
                    Tensor g = compiled->execute_for_input(static_cast<int>(i), primals, *dY);
                    if (dxPtr) {
                        if (dxPtr->device != g.device) {
                            throw std::runtime_error("gradIns[" + std::to_string(i) + "] device mismatch");
                        }
                        if (dxPtr->dtype != g.dtype) {
                            throw std::runtime_error("gradIns[" + std::to_string(i) + "] dtype mismatch");
                        }
                        const int64_t gElems = static_cast<int64_t>(g.rows) * static_cast<int64_t>(g.cols);
                        const int64_t dxElems = static_cast<int64_t>(dxPtr->rows) * static_cast<int64_t>(dxPtr->cols);
                        if (gElems < 0 || dxElems < gElems) {
                            throw std::runtime_error("gradIns[" + std::to_string(i) + "] too small for gradient");
                        }
                        if (gElems > 0) {
                            brotensor::copy_d2d(g, 0, *dxPtr, 0, static_cast<int>(gElems));
                        }
                    } else {
                        computedGrad = std::move(g);
                    }
                BROTENSOR_API_CATCH("runJitBackwardInput")
                if (!dxPtr) {
                    auto handle = std::make_unique<GpuTensorHandle>(std::move(computedGrad));
                    dxPin = ev::Persistent(g_gpuTensorClass.createInstance(std::move(handle)));
                }
                outs.set(static_cast<uint32_t>(i), dxPin.get());
            }
            return outs.build();
        },
        3, "runBackward"));

    ev::ObjectBuilder fb(fnObj.get());
    fb.set("verification", verFrozen.get());
    fb.set("handleId", handleId);
    return fb.build();
}

} // namespace

void installTensorExtra(bronze::Value ns) {
    // ---- GpuTensor.prototype INT32 storage methods -------------------------
    if (bronze::Value protoVal = g_gpuTensorClass.prototype(); ev::isObject(protoVal)) {
        ev::ObjectBuilder proto(protoVal);

        proto.def("uploadInt32", 1, [](bronze::Value self, std::span<const bronze::Value> a) -> bronze::Value {
            ev::Persistent selfPin(self);
            ev::Persistent dataPin(argAt(a, 0));
            Tensor* t = requireTensor(selfPin.get(), "uploadInt32", "this");
            bronze::Value dataVal = dataPin.get();
            if (ev::isUndefined(dataVal) || ev::isNull(dataVal)) {
                ev::throwTypeError("uploadInt32: data is required");
            }

            std::vector<int32_t> tmp;
            const int32_t* ptr = nullptr;
            size_t len = 0;

            ev::TypedArrayInfo ta = ev::typedArrayInfo(dataPin.get());
            if (ta && ta.elementKind == ev::elements::Int32) {
                ptr = reinterpret_cast<const int32_t*>(ta.data);
                len = ta.elementCount;
            } else if (ev::isObject(dataPin.get())) {
                bronze::Value lenVal = ev::getProperty(dataPin.get(), "length");
                if (!ev::isNumber(lenVal)) {
                    ev::throwTypeError("uploadInt32: data must be an Int32Array or array");
                }
                const double lenD = ev::toDouble(lenVal);
                if (!std::isfinite(lenD) || lenD < 0.0 || lenD > static_cast<double>(INT_MAX)) {
                    setError("uploadInt32: invalid array length");
                }
                len = static_cast<size_t>(lenD);
                tmp.reserve(std::min<size_t>(len, 4096));
                for (size_t i = 0; i < len; ++i) {
                    tmp.push_back(toInt32Js(ev::toDouble(ev::getElement(dataPin.get(), static_cast<uint32_t>(i)))));
                }
                ptr = tmp.data();
                t = requireTensor(selfPin.get(), "uploadInt32", "this");
            } else {
                ev::throwTypeError("uploadInt32: data must be an Int32Array or array");
            }

            if (len > static_cast<size_t>(INT_MAX)) {
                setError("uploadInt32: too many elements");
            }
            int r = t->rows, c = t->cols;
            if (static_cast<int64_t>(r) * c != static_cast<int64_t>(len)) {
                r = static_cast<int>(len);
                c = 1;
            }
            BROTENSOR_API_TRY
                *t = Tensor::from_raw_bytes_on(brotensor::default_device(), ptr, r, c,
                                                brotensor::Dtype::INT32, len * sizeof(int32_t));
            BROTENSOR_API_CATCH("uploadInt32")
            return ev::undefined();
        });

        proto.def("downloadInt32", 0, [](bronze::Value self, std::span<const bronze::Value>) -> bronze::Value {
            Tensor* t = requireTensor(self, "downloadInt32", "this");
            if (t->empty()) {
                return ev::createTypedArray(ev::elements::Int32, 0);
            }
            if (t->dtype != brotensor::Dtype::INT32) {
                setError(std::string("downloadInt32: tensor is ") + dtypeToString(t->dtype) + ", expected int32");
            }
            std::vector<int32_t> buf;
            BROTENSOR_API_TRY
                const Tensor host = t->to(brotensor::Device::CPU);
                buf.resize(static_cast<size_t>(host.size()));
                std::memcpy(buf.data(), host.host_raw(), buf.size() * sizeof(int32_t));
            BROTENSOR_API_CATCH("downloadInt32")
            ev::Persistent arr(ev::createTypedArray(ev::elements::Int32, static_cast<uint32_t>(buf.size())));
            ev::fillTypedArray(arr.get(),
                               std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(buf.data()),
                                                        buf.size() * sizeof(int32_t)));
            return arr.get();
        });
    }

    ev::ObjectBuilder b(ns);

    // ---- LinearActivation / LinearEpilogue constants ----------------------
    {
        ev::ObjectBuilder act;
        act.set("none", 0);
        act.set("relu", 1);
        act.set("geluTanh", 2);
        act.set("geluExact", 3);
        act.set("silu", 4);
        act.set("quickGelu", 5);
        b.set("LinearActivation", ev::freeze(act.build()));
    }
    {
        ev::ObjectBuilder epi;
        epi.set("store", 0);
        epi.set("accumulate", 1);
        epi.set("geglu", 2);
        epi.set("fastAccum", 16);
        b.set("LinearEpilogue", ev::freeze(epi.build()));
    }

    // ---- bias adds + axpby -------------------------------------------------
    b.def("addChannelBiasInplace", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "addChannelBiasInplace";
        Tensor* Y = requireTensor(argAt(a, 0), lb, "y");
        Tensor* B = requireTensor(argAt(a, 1), lb, "bias");
        const int32_t C = intArg(argAt(a, 2), 0);
        const int32_t L = intArg(argAt(a, 3), 0);
        needFloat(lb, "y", Y);
        needSameDtype(lb, "bias", B, Y);
        const int64_t n = prod({C, L});
        if (n < 0) setError(std::string(lb) + ": negative C or L");
        if (n != Y->size()) {
            setError(std::string(lb) + ": y holds " + std::to_string(Y->size()) + " elements, C*L is " +
                     std::to_string(n));
        }
        needElems(lb, "bias", B, C);
        BROTENSOR_API_TRY
            brotensor::add_channel_bias_inplace(*Y, *B, C, L);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("addRowBiasInplace", 2, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "addRowBiasInplace";
        Tensor* Y = requireTensor(argAt(a, 0), lb, "Y");
        Tensor* B = requireTensor(argAt(a, 1), lb, "bias");
        needFloat(lb, "Y", Y);
        needSameDtype(lb, "bias", B, Y);
        if (B->size() != Y->cols) {
            setError(std::string(lb) + ": bias holds " + std::to_string(B->size()) + " elements, Y has " +
                     std::to_string(Y->cols) + " columns");
        }
        BROTENSOR_API_TRY
            brotensor::add_row_bias_inplace(*Y, *B);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("axpbyInplace", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "axpbyInplace";
        Tensor* Y = requireTensor(argAt(a, 0), lb, "y");
        Tensor* X = requireTensor(argAt(a, 1), lb, "x");
        const double alpha = numArg(argAt(a, 2), 1.0);
        const double beta = numArg(argAt(a, 3), 1.0);
        needFloat(lb, "y", Y);
        needSameDtype(lb, "x", X, Y);
        needSameSize(lb, "x", X, Y);
        BROTENSOR_API_TRY
            brotensor::axpby_inplace(*Y, *X, static_cast<float>(alpha), static_cast<float>(beta));
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- sin / cos / rsqrt -------------------------------------------------
    defFp32UnaryFwd<brotensor::sin_forward>(b, "sinForward", "x", "y");
    defFp32UnaryBwd<brotensor::sin_backward>(b, "sinBackward", "x");
    defFp32UnaryFwd<brotensor::cos_forward>(b, "cosForward", "x", "y");
    defFp32UnaryBwd<brotensor::cos_backward>(b, "cosBackward", "x");
    defFp32UnaryFwd<brotensor::rsqrt_forward>(b, "rsqrtForward", "x", "y");
    defFp32UnaryBwd<brotensor::rsqrt_backward>(b, "rsqrtBackward", "y");

    // ---- pixel norm --------------------------------------------------------
    b.def("pixelNormForward", 3, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "pixelNormForward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        const double eps = numArg(argAt(a, 1), 1e-8);
        Tensor* Y = requireTensor(argAt(a, 2), lb, "Y");
        needDtype(lb, "X", X, brotensor::Dtype::FP32);
        BROTENSOR_API_TRY
            brotensor::pixel_norm_forward(*X, static_cast<float>(eps), *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("pixelNormBackward", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "pixelNormBackward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* dY = requireTensor(argAt(a, 1), lb, "dY");
        const double eps = numArg(argAt(a, 2), 1e-8);
        Tensor* dX = requireTensor(argAt(a, 3), lb, "dX");
        fp32Pair(lb, X, "X", dY);
        BROTENSOR_API_TRY
            brotensor::pixel_norm_backward(*X, *dY, static_cast<float>(eps), *dX);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- thresholds + row counts -------------------------------------------
    b.def("thresholdU8", 3, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "thresholdU8";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        const double t = numArg(argAt(a, 1), 0.0);
        Tensor* Y = requireTensor(argAt(a, 2), lb, "Y");
        needFloat(lb, "X", X);
        BROTENSOR_API_TRY
            brotensor::threshold_u8(*X, static_cast<float>(t), *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("rowsCountAbove", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "rowsCountAbove";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        const double tLo = numArg(argAt(a, 1), 0.0);
        const double tHi = numArg(argAt(a, 2), 0.0);
        Tensor* counts = requireTensor(argAt(a, 3), lb, "counts");
        needFloat(lb, "X", X);
        BROTENSOR_API_TRY
            brotensor::rows_count_above(*X, static_cast<float>(tLo), static_cast<float>(tHi), *counts);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- softmax -----------------------------------------------------------
    b.def("softmaxRowsForward", 4, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "softmaxRowsForward";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        Tensor* y = requireTensor(argAt(a, 1), lb, "Y");
        const int32_t rows = intArg(argAt(a, 2), x->rows);
        const int32_t cols = intArg(argAt(a, 3), x->cols);
        needFloat(lb, "X", x);
        needElems(lb, "X", x, prod({rows, cols}));
        BROTENSOR_API_TRY
            brotensor::softmax_rows_forward(*x, *y, rows, cols);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("softmaxXent", 5, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "softmaxXent";
        Tensor* L = requireTensor(argAt(a, 0), lb, "logits");
        Tensor* T = requireTensor(argAt(a, 1), lb, "target");
        Tensor* probs = requireTensor(argAt(a, 2), lb, "probs");
        Tensor* dLogits = requireTensor(argAt(a, 3), lb, "dLogits");
        Tensor* M = optionalTensor(argAt(a, 4), lb, "mask");
        needDtype(lb, "logits", L, brotensor::Dtype::FP32);
        needDtype(lb, "target", T, brotensor::Dtype::FP32);
        needSameSize(lb, "target", T, L);
        optF32Elems(lb, "mask", M, L->size());
        double loss = 0.0;
        BROTENSOR_API_TRY
            loss = brotensor::softmax_xent(*L, *T, *probs, *dLogits,
                                           M ? static_cast<const float*>(M->data) : nullptr);
        BROTENSOR_API_CATCH(lb)
        return ev::fromDouble(loss);
    });

    // ---- strided copy, row scatter, segment stats --------------------------
    b.def("copyD2DStrided", 8, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "copyD2DStrided";
        Tensor* S = requireTensor(argAt(a, 0), lb, "src");
        const int32_t srcOff = intArg(argAt(a, 1), 0);
        const int32_t srcPitch = intArg(argAt(a, 2), 0);
        Tensor* D = requireTensor(argAt(a, 3), lb, "dst");
        const int32_t dstOff = intArg(argAt(a, 4), 0);
        const int32_t dstPitch = intArg(argAt(a, 5), 0);
        const int32_t width = intArg(argAt(a, 6), 0);
        const int32_t height = intArg(argAt(a, 7), 0);
        needSameDtype(lb, "dst", D, S);
        if (width < 0 || height < 0 || srcOff < 0 || dstOff < 0) {
            setError(std::string(lb) + ": offsets, width and height must be non-negative");
        }
        if (srcPitch < width || dstPitch < width) {
            setError(std::string(lb) + ": pitch must be >= width");
        }
        if (width == 0 || height == 0) return ev::undefined();
        const int64_t srcNeed = static_cast<int64_t>(srcOff) + static_cast<int64_t>(height - 1) * srcPitch + width;
        const int64_t dstNeed = static_cast<int64_t>(dstOff) + static_cast<int64_t>(height - 1) * dstPitch + width;
        needElems(lb, "src", S, srcNeed);
        needElems(lb, "dst", D, dstNeed);
        BROTENSOR_API_TRY
            brotensor::copy_d2d_strided(*S, srcOff, srcPitch, *D, dstOff, dstPitch, width, height);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("scatterRows", 3, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "scatterRows";
        Tensor* y = requireTensor(argAt(a, 0), lb, "Y");
        Tensor* I = requireTensor(argAt(a, 1), lb, "Idx");
        Tensor* x = requireTensor(argAt(a, 2), lb, "X");
        needFloat(lb, "Y", y);
        needSameDtype(lb, "X", x, y);
        if (x->empty()) setError(std::string(lb) + ": X must be allocated (it is updated in place)");
        if (x->cols != y->cols) {
            setError(std::string(lb) + ": X has " + std::to_string(x->cols) + " columns, Y has " +
                     std::to_string(y->cols));
        }
        if (I->rows != y->rows || I->cols != 1) {
            setError(std::string(lb) + ": Idx must be (" + std::to_string(y->rows) +
                     ", 1), one row index per Y row");
        }
        std::vector<int32_t> idx;
        hostInt32(lb, "Idx", I, y->rows, idx);
        needIndicesIn(lb, "Idx", idx, y->rows, 0, x->rows);
        BROTENSOR_API_TRY
            Tensor scratch;
            brotensor::scatter_rows(*y, int32Operand(*I, idx, scratch), *x);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("segmentSoftmaxStats", 3, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "segmentSoftmaxStats";
        Tensor* L = requireTensor(argAt(a, 0), lb, "logits");
        Tensor* O = requireTensor(argAt(a, 1), lb, "segOffsets");
        Tensor* out = requireTensor(argAt(a, 2), lb, "out");
        needFloat(lb, "logits", L);
        if (O->cols != 1 || O->rows < 1) setError(std::string(lb) + ": segOffsets must be (S+1, 1)");
        std::vector<int32_t> off;
        hostInt32(lb, "segOffsets", O, O->rows, off);
        const int64_t K = L->size();
        for (size_t s = 0; s < off.size(); ++s) {
            if (off[s] < 0 || off[s] > K || (s > 0 && off[s] < off[s - 1])) {
                setError(std::string(lb) + ": segOffsets must be non-decreasing within [0, " +
                         std::to_string(K) + "]; entry " + std::to_string(s) + " is " +
                         std::to_string(off[s]));
            }
        }
        BROTENSOR_API_TRY
            Tensor scratch;
            brotensor::segment_softmax_stats(*L, int32Operand(*O, off, scratch), *out);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- masked-diffusion token selection ----------------------------------
    b.def("maskedDiffusionScores", 10, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "maskedDiffusionScores";
        Tensor* L = requireTensor(argAt(a, 0), lb, "logits");
        Tensor* tk = requireTensor(argAt(a, 1), lb, "tokens");
        const int32_t T = intArg(argAt(a, 2), 0);
        const int32_t C = intArg(argAt(a, 3), 0);
        const int32_t V = intArg(argAt(a, 4), 0);
        const int32_t maskId = intArg(argAt(a, 5), 0);
        bronze::Value optsVal = argAt(a, 6);
        double guidanceScale = 0.0, layerPenalty = 0.0, posTemp = 0.0, clsTemp = 0.0, clsTopFrac = 1.0;
        uint64_t seed = 0;
        if (!ev::isUndefined(optsVal) && !ev::isNull(optsVal)) {
            if (!ev::isObject(optsVal) || ev::isFunction(optsVal)) {
                ev::throwTypeError("maskedDiffusionScores: opts must be an object or null");
            }
            ev::Persistent o(optsVal);
            guidanceScale = numArg(ev::getProperty(o.get(), "guidanceScale"), 0.0);
            layerPenalty = numArg(ev::getProperty(o.get(), "layerPenalty"), 0.0);
            posTemp = numArg(ev::getProperty(o.get(), "positionTemperature"), 0.0);
            clsTemp = numArg(ev::getProperty(o.get(), "classTemperature"), 0.0);
            clsTopFrac = numArg(ev::getProperty(o.get(), "classTopFrac"), 1.0);
            seed = readSeedValue(ev::getProperty(o.get(), "seed"), 0, lb);
        }
        Tensor* pred = requireTensor(argAt(a, 7), lb, "pred");
        Tensor* scores = requireTensor(argAt(a, 8), lb, "scores");
        Tensor* confidence = requireTensor(argAt(a, 9), lb, "confidence");

        if (T < 1 || C < 1 || V < 1) setError(std::string(lb) + ": T, C and V must be >= 1");
        needRange(lb, "maskId", maskId, 0, static_cast<int64_t>(V) - 1);
        const int64_t R = guidanceScale != 0.0 ? 2 * static_cast<int64_t>(T) : T;
        needDtype(lb, "logits", L, brotensor::Dtype::FP32);
        needElems(lb, "logits", L, prod({R, C, V}));
        needExtent(lb, "C*T", prod({C, T}));
        std::vector<int32_t> tok;
        hostInt32(lb, "tokens", tk, prod({C, T}), tok);
        BROTENSOR_API_TRY
            Tensor scratch;
            const Tensor& tokI = int32Operand(*tk, tok, scratch);
            brotensor::masked_diffusion_scores(*L, tokI, T, C, V, maskId,
                                               static_cast<float>(guidanceScale),
                                               static_cast<float>(layerPenalty),
                                               static_cast<float>(posTemp),
                                               static_cast<float>(clsTemp),
                                               static_cast<float>(clsTopFrac),
                                               seed, *pred, *scores, *confidence);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("maskedDiffusionCommit", 6, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "maskedDiffusionCommit";
        Tensor* P = requireTensor(argAt(a, 0), lb, "pred");
        Tensor* I = requireTensor(argAt(a, 1), lb, "idx");
        const int32_t k = intArg(argAt(a, 2), 0);
        const int32_t step = intArg(argAt(a, 3), 0);
        Tensor* Tk = requireTensor(argAt(a, 4), lb, "tokens");
        Tensor* U = requireTensor(argAt(a, 5), lb, "unmaskStep");

        needDtype(lb, "pred", P, brotensor::Dtype::INT32);
        needDtype(lb, "tokens", Tk, brotensor::Dtype::INT32);
        needDtype(lb, "unmaskStep", U, brotensor::Dtype::INT32);
        needSameSize(lb, "tokens", Tk, P);
        needSameSize(lb, "unmaskStep", U, P);
        if (k < 0) setError(std::string(lb) + ": k must be >= 0");
        if (k == 0) return ev::undefined();

        std::vector<int32_t> idxVals;
        if (I->dtype == brotensor::Dtype::INT32) {
            needElems(lb, "idx", I, k);
        } else {
            hostInt32(lb, "idx", I, k, idxVals);
        }
        BROTENSOR_API_TRY
            Tensor scratch;
            const Tensor* use = (I->dtype == brotensor::Dtype::INT32)
                ? I
                : &int32Operand(*I, idxVals, scratch);
            brotensor::masked_diffusion_commit(*P, *use, k, step, *Tk, *U);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- verified fused backward trace JIT ---------------------------------
    b.def("jitBackward", 2, runJitBackward);
}

} // namespace brotensor::api
