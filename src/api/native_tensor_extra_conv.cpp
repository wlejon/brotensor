// native_tensor_extra_conv.cpp — image / convolution extra bindings:
// StyleGAN3-R ops (bias_act, upfirdn2d, modulated_conv2d, filtered_lrelu),
// deformable conv2d, 2x pixel-shuffle upsample and DiT unpatchify.

#include "native_tensor_extra_util.h"
#include "api_internal.h"

#include <cmath>
#include <string>

namespace brotensor::api {

using namespace brotensor::api::extra;

namespace {

namespace ev = bronze::embed;
using brotensor::Tensor;

constexpr double kSqrt2 = 1.41421356237309504880;

// upfirdn2d's output extent along one axis:
//   ((in*up + pad0 + pad1) - f) / down + 1, which needs the padded input to
// cover the filter.
inline void firExtent(const char* lb, const char* axis, int64_t in, int64_t up, int64_t down,
                      int64_t pad0, int64_t pad1, int64_t f, int64_t& out) {
    const int64_t padded = in * up + pad0 + pad1;
    if (padded < f) {
        setError(std::string(lb) + ": the padded " + axis + " extent " + std::to_string(padded) +
                 " is smaller than the filter (" + std::to_string(f) + ")");
    }
    out = (padded - f) / down + 1;
    needExtent(lb, axis, out);
}

// The upfirdn2d argument block shared by the forward and backward.
inline void firArgs(const char* lb, const Tensor* X, const char* xn, const Tensor* f,
                    int32_t N, int32_t C, int32_t H, int32_t W, int32_t fH, int32_t fW,
                    int32_t upX, int32_t upY, int32_t downX, int32_t downY,
                    int32_t padX0, int32_t padX1, int32_t padY0, int32_t padY1,
                    int64_t& Ho, int64_t& Wo) {
    needFloat(lb, xn, X);
    needSameDtype(lb, "f", f, X);
    if (N < 1 || C < 1 || H < 1 || W < 1 || fH < 1 || fW < 1) {
        setError(std::string(lb) + ": N, C, H, W, fH and fW must be >= 1");
    }
    if (upX < 1 || upY < 1 || downX < 1 || downY < 1) {
        setError(std::string(lb) + ": up / down factors must be >= 1");
    }
    if (f->rows != fH || f->cols != fW) {
        setError(std::string(lb) + ": f must be (fH, fW) = (" + std::to_string(fH) + ", " +
                 std::to_string(fW) + ")");
    }
    firExtent(lb, "H_out", H, upY, downY, padY0, padY1, fH, Ho);
    firExtent(lb, "W_out", W, upX, downX, padX0, padX1, fW, Wo);
    needExtent(lb, "C*H_out*W_out", prod({C, Ho, Wo}));
}

// modulated_conv2d's shared argument block.
inline void modConvArgs(const char* lb, const Tensor* X, const Tensor* Wt, const Tensor* s,
                        int32_t N, int32_t Cin, int32_t H, int32_t Wd, int32_t Cout,
                        int32_t kH, int32_t kW, int32_t padH, int32_t padW,
                        int64_t& Ho, int64_t& Wo) {
    needFloat(lb, "X", X);
    needSameDtype(lb, "W", Wt, X);
    needSameDtype(lb, "s", s, X);
    if (N < 1 || Cin < 1 || H < 1 || Wd < 1 || Cout < 1 || kH < 1 || kW < 1 || padH < 0 || padW < 0) {
        setError(std::string(lb) + ": dims and kernel must be >= 1, padding >= 0");
    }
    Ho = static_cast<int64_t>(H) + 2 * static_cast<int64_t>(padH) - (kH - 1);
    Wo = static_cast<int64_t>(Wd) + 2 * static_cast<int64_t>(padW) - (kW - 1);
    needExtent(lb, "H_out", Ho);
    needExtent(lb, "W_out", Wo);
    needExtent(lb, "C_out*H_out*W_out", prod({Cout, Ho, Wo}));
    needElems(lb, "X", X, prod({N, Cin, H, Wd}));
    needElems(lb, "W", Wt, prod({Cout, Cin, kH, kW}));
    needElems(lb, "s", s, prod({N, Cin}));
}

// filtered_lrelu's shared argument block.
inline void flreluArgs(const char* lb, const Tensor* X, const Tensor* fu, const Tensor* fd,
                       const Tensor* b, int32_t N, int32_t C, int32_t H, int32_t W,
                       int32_t up, int32_t down, int32_t padX0, int32_t padX1,
                       int32_t padY0, int32_t padY1,
                       int64_t& Hu, int64_t& Wu, int64_t& Ho, int64_t& Wo) {
    needFloat(lb, "X", X);
    needSameDtype(lb, "fu", fu, X);
    needSameDtype(lb, "fd", fd, X);
    if (N < 1 || C < 1 || H < 1 || W < 1 || up < 1 || down < 1) {
        setError(std::string(lb) + ": N, C, H, W, up and down must be >= 1");
    }
    if (fu->empty() || fd->empty()) {
        setError(std::string(lb) + ": fu and fd must be non-empty filters");
    }
    needElems(lb, "X", X, prod({N, C, H, W}));
    optElems(lb, "b", b, C, X);
    firExtent(lb, "upsampled H", H, up, 1, padY0, padY1, fu->rows, Hu);
    firExtent(lb, "upsampled W", W, up, 1, padX0, padX1, fu->cols, Wu);
    needExtent(lb, "C*H_up*W_up", prod({C, Hu, Wu}));
    firExtent(lb, "H_out", Hu, 1, down, 0, 0, fd->rows, Ho);
    firExtent(lb, "W_out", Wu, 1, down, 0, 0, fd->cols, Wo);
}

} // namespace

void installTensorExtraConv(bronze::Value ns) {
    ev::ObjectBuilder b(ns);

    // ---- bias_act ----------------------------------------------------------
    b.def("biasActForward", 10, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "biasActForward";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        Tensor* bias = optionalTensor(argAt(a, 1), lb, "b");
        const int32_t N = intArg(argAt(a, 2), 0);
        const int32_t C = intArg(argAt(a, 3), 0);
        const int32_t HW = intArg(argAt(a, 4), 0);
        const int32_t act = intArg(argAt(a, 5), 0);
        const double alpha = numArg(argAt(a, 6), 0.2);
        const double gain = numArg(argAt(a, 7), act == 1 ? kSqrt2 : 1.0);
        const double clamp = numArg(argAt(a, 8), -1.0);
        Tensor* Y = requireTensor(argAt(a, 9), lb, "Y");

        needFloat(lb, "X", x);
        needRange(lb, "act", act, 0, 1);
        if (N < 1 || C < 1 || HW < 1) setError(std::string(lb) + ": N, C and HW must be >= 1");
        needElems(lb, "X", x, prod({N, C, HW}));
        optElems(lb, "b", bias, C, x);
        BROTENSOR_API_TRY
            brotensor::bias_act_forward(*x, bias, N, C, HW, act, static_cast<float>(alpha),
                                        static_cast<float>(gain), static_cast<float>(clamp), *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("biasActBackward", 12, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "biasActBackward";
        Tensor* dy = requireTensor(argAt(a, 0), lb, "dY");
        Tensor* x = requireTensor(argAt(a, 1), lb, "X");
        Tensor* bias = optionalTensor(argAt(a, 2), lb, "b");
        const int32_t N = intArg(argAt(a, 3), 0);
        const int32_t C = intArg(argAt(a, 4), 0);
        const int32_t HW = intArg(argAt(a, 5), 0);
        const int32_t act = intArg(argAt(a, 6), 0);
        const double alpha = numArg(argAt(a, 7), 0.2);
        const double gain = numArg(argAt(a, 8), act == 1 ? kSqrt2 : 1.0);
        const double clamp = numArg(argAt(a, 9), -1.0);
        Tensor* dX = requireTensor(argAt(a, 10), lb, "dX");
        Tensor* dB = optionalTensor(argAt(a, 11), lb, "dB");

        needFloat(lb, "X", x);
        needSameDtype(lb, "dY", dy, x);
        needRange(lb, "act", act, 0, 1);
        if (N < 1 || C < 1 || HW < 1) setError(std::string(lb) + ": N, C and HW must be >= 1");
        const int64_t n = prod({N, C, HW});
        needElems(lb, "X", x, n);
        needElems(lb, "dY", dy, n);
        optElems(lb, "b", bias, C, x);
        optElems(lb, "dB", dB, C, x);
        BROTENSOR_API_TRY
            brotensor::bias_act_backward(*dy, *x, bias, N, C, HW, act, static_cast<float>(alpha),
                                         static_cast<float>(gain), static_cast<float>(clamp), *dX, dB);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- upfirdn2d ---------------------------------------------------------
    b.def("upfirdn2dForward", 19, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "upfirdn2dForward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* f = requireTensor(argAt(a, 1), lb, "f");
        const int32_t N = intArg(argAt(a, 2), 0);
        const int32_t C = intArg(argAt(a, 3), 0);
        const int32_t H = intArg(argAt(a, 4), 0);
        const int32_t W = intArg(argAt(a, 5), 0);
        const int32_t fH = intArg(argAt(a, 6), f->rows);
        const int32_t fW = intArg(argAt(a, 7), f->cols);
        const int32_t upX = intArg(argAt(a, 8), 1);
        const int32_t upY = intArg(argAt(a, 9), 1);
        const int32_t downX = intArg(argAt(a, 10), 1);
        const int32_t downY = intArg(argAt(a, 11), 1);
        const int32_t padX0 = intArg(argAt(a, 12), 0);
        const int32_t padX1 = intArg(argAt(a, 13), 0);
        const int32_t padY0 = intArg(argAt(a, 14), 0);
        const int32_t padY1 = intArg(argAt(a, 15), 0);
        const bool flipFilter = boolArg(argAt(a, 16), false);
        const double gain = numArg(argAt(a, 17), 1.0);
        Tensor* Y = requireTensor(argAt(a, 18), lb, "Y");

        int64_t Ho = 0, Wo = 0;
        firArgs(lb, X, "X", f, N, C, H, W, fH, fW, upX, upY, downX, downY, padX0, padX1, padY0, padY1, Ho, Wo);
        needElems(lb, "X", X, prod({N, C, H, W}));
        BROTENSOR_API_TRY
            brotensor::upfirdn2d_forward(*X, *f, N, C, H, W, fH, fW, upX, upY, downX, downY,
                                         padX0, padX1, padY0, padY1, flipFilter,
                                         static_cast<float>(gain), *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("upfirdn2dBackward", 19, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "upfirdn2dBackward";
        Tensor* dY = requireTensor(argAt(a, 0), lb, "dY");
        Tensor* f = requireTensor(argAt(a, 1), lb, "f");
        const int32_t N = intArg(argAt(a, 2), 0);
        const int32_t C = intArg(argAt(a, 3), 0);
        const int32_t H = intArg(argAt(a, 4), 0);
        const int32_t W = intArg(argAt(a, 5), 0);
        const int32_t fH = intArg(argAt(a, 6), f->rows);
        const int32_t fW = intArg(argAt(a, 7), f->cols);
        const int32_t upX = intArg(argAt(a, 8), 1);
        const int32_t upY = intArg(argAt(a, 9), 1);
        const int32_t downX = intArg(argAt(a, 10), 1);
        const int32_t downY = intArg(argAt(a, 11), 1);
        const int32_t padX0 = intArg(argAt(a, 12), 0);
        const int32_t padX1 = intArg(argAt(a, 13), 0);
        const int32_t padY0 = intArg(argAt(a, 14), 0);
        const int32_t padY1 = intArg(argAt(a, 15), 0);
        const bool flipFilter = boolArg(argAt(a, 16), false);
        const double gain = numArg(argAt(a, 17), 1.0);
        Tensor* dX = requireTensor(argAt(a, 18), lb, "dX");

        int64_t Ho = 0, Wo = 0;
        firArgs(lb, dY, "dY", f, N, C, H, W, fH, fW, upX, upY, downX, downY, padX0, padX1, padY0, padY1, Ho, Wo);
        needExtent(lb, "C*H*W", prod({C, H, W}));
        needElems(lb, "dY", dY, prod({N, C, Ho, Wo}));
        BROTENSOR_API_TRY
            brotensor::upfirdn2d_backward(*dY, *f, N, C, H, W, fH, fW, upX, upY, downX, downY,
                                          padX0, padX1, padY0, padY1, flipFilter,
                                          static_cast<float>(gain), *dX);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- modulated_conv2d --------------------------------------------------
    b.def("modulatedConv2dForward", 16, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "modulatedConv2dForward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* W = requireTensor(argAt(a, 1), lb, "W");
        Tensor* s = requireTensor(argAt(a, 2), lb, "s");
        const int32_t N = intArg(argAt(a, 3), 0);
        const int32_t Cin = intArg(argAt(a, 4), 0);
        const int32_t H = intArg(argAt(a, 5), 0);
        const int32_t Wd = intArg(argAt(a, 6), 0);
        const int32_t Cout = intArg(argAt(a, 7), 0);
        const int32_t kH = intArg(argAt(a, 8), 1);
        const int32_t kW = intArg(argAt(a, 9), 1);
        const int32_t padH = intArg(argAt(a, 10), 0);
        const int32_t padW = intArg(argAt(a, 11), 0);
        const bool demodulate = boolArg(argAt(a, 12), true);
        const double eps = numArg(argAt(a, 13), 1e-8);
        Tensor* dcoef = requireTensor(argAt(a, 14), lb, "dcoef");
        Tensor* Y = requireTensor(argAt(a, 15), lb, "Y");

        int64_t Ho = 0, Wo = 0;
        modConvArgs(lb, X, W, s, N, Cin, H, Wd, Cout, kH, kW, padH, padW, Ho, Wo);
        BROTENSOR_API_TRY
            brotensor::modulated_conv2d_forward(*X, *W, *s, N, Cin, H, Wd, Cout, kH, kW,
                                                padH, padW, demodulate, static_cast<float>(eps),
                                                *dcoef, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("modulatedConv2dBackward", 19, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "modulatedConv2dBackward";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        Tensor* W = requireTensor(argAt(a, 1), lb, "W");
        Tensor* s = requireTensor(argAt(a, 2), lb, "s");
        Tensor* dcoef = requireTensor(argAt(a, 3), lb, "dcoef");
        Tensor* dY = requireTensor(argAt(a, 4), lb, "dY");
        const int32_t N = intArg(argAt(a, 5), 0);
        const int32_t Cin = intArg(argAt(a, 6), 0);
        const int32_t H = intArg(argAt(a, 7), 0);
        const int32_t Wd = intArg(argAt(a, 8), 0);
        const int32_t Cout = intArg(argAt(a, 9), 0);
        const int32_t kH = intArg(argAt(a, 10), 1);
        const int32_t kW = intArg(argAt(a, 11), 1);
        const int32_t padH = intArg(argAt(a, 12), 0);
        const int32_t padW = intArg(argAt(a, 13), 0);
        const bool demodulate = boolArg(argAt(a, 14), true);
        const double eps = numArg(argAt(a, 15), 1e-8);
        Tensor* dX = requireTensor(argAt(a, 16), lb, "dX");
        Tensor* dW = optionalTensor(argAt(a, 17), lb, "dW");
        Tensor* ds = requireTensor(argAt(a, 18), lb, "ds");

        int64_t Ho = 0, Wo = 0;
        modConvArgs(lb, x, W, s, N, Cin, H, Wd, Cout, kH, kW, padH, padW, Ho, Wo);
        needDtype(lb, "dcoef", dcoef, brotensor::Dtype::FP32);
        needElems(lb, "dcoef", dcoef, prod({N, Cout}));
        needSameDtype(lb, "dY", dY, x);
        needElems(lb, "dY", dY, prod({N, Cout, Ho, Wo}));
        if (dW && !dW->empty()) {
            needSameDtype(lb, "dW", dW, x);
            needElems(lb, "dW", dW, prod({Cout, Cin, kH, kW}));
        }
        BROTENSOR_API_TRY
            Tensor skip;
            Tensor& dWref = (dW && !dW->empty()) ? *dW : skip;
            brotensor::modulated_conv2d_backward(*x, *W, *s, *dcoef, *dY, N, Cin, H, Wd, Cout,
                                                 kH, kW, padH, padW, demodulate,
                                                 static_cast<float>(eps), *dX, dWref, *ds);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- filtered_lrelu ----------------------------------------------------
    b.def("filteredLreluForward", 20, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "filteredLreluForward";
        Tensor* X = requireTensor(argAt(a, 0), lb, "X");
        Tensor* fu = requireTensor(argAt(a, 1), lb, "fu");
        Tensor* fd = requireTensor(argAt(a, 2), lb, "fd");
        Tensor* bias = optionalTensor(argAt(a, 3), lb, "b");
        const int32_t N = intArg(argAt(a, 4), 0);
        const int32_t C = intArg(argAt(a, 5), 0);
        const int32_t H = intArg(argAt(a, 6), 0);
        const int32_t W = intArg(argAt(a, 7), 0);
        const int32_t up = intArg(argAt(a, 8), 1);
        const int32_t down = intArg(argAt(a, 9), 1);
        const int32_t padX0 = intArg(argAt(a, 10), 0);
        const int32_t padX1 = intArg(argAt(a, 11), 0);
        const int32_t padY0 = intArg(argAt(a, 12), 0);
        const int32_t padY1 = intArg(argAt(a, 13), 0);
        const double gain = numArg(argAt(a, 14), kSqrt2);
        const double slope = numArg(argAt(a, 15), 0.2);
        const double clamp = numArg(argAt(a, 16), -1.0);
        Tensor* upBuf = requireTensor(argAt(a, 17), lb, "upBuf");
        Tensor* actBuf = requireTensor(argAt(a, 18), lb, "actBuf");
        Tensor* Y = requireTensor(argAt(a, 19), lb, "Y");

        int64_t Hu = 0, Wu = 0, Ho = 0, Wo = 0;
        flreluArgs(lb, X, fu, fd, bias, N, C, H, W, up, down, padX0, padX1, padY0, padY1, Hu, Wu, Ho, Wo);
        BROTENSOR_API_TRY
            brotensor::filtered_lrelu_forward(*X, *fu, *fd, bias, N, C, H, W, up, down,
                                              padX0, padX1, padY0, padY1, static_cast<float>(gain),
                                              static_cast<float>(slope), static_cast<float>(clamp),
                                              *upBuf, *actBuf, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("filteredLreluBackward", 21, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "filteredLreluBackward";
        Tensor* dY = requireTensor(argAt(a, 0), lb, "dY");
        Tensor* x = requireTensor(argAt(a, 1), lb, "X");
        Tensor* fu = requireTensor(argAt(a, 2), lb, "fu");
        Tensor* fd = requireTensor(argAt(a, 3), lb, "fd");
        Tensor* bias = optionalTensor(argAt(a, 4), lb, "b");
        const int32_t N = intArg(argAt(a, 5), 0);
        const int32_t C = intArg(argAt(a, 6), 0);
        const int32_t H = intArg(argAt(a, 7), 0);
        const int32_t W = intArg(argAt(a, 8), 0);
        const int32_t up = intArg(argAt(a, 9), 1);
        const int32_t down = intArg(argAt(a, 10), 1);
        const int32_t padX0 = intArg(argAt(a, 11), 0);
        const int32_t padX1 = intArg(argAt(a, 12), 0);
        const int32_t padY0 = intArg(argAt(a, 13), 0);
        const int32_t padY1 = intArg(argAt(a, 14), 0);
        const double gain = numArg(argAt(a, 15), kSqrt2);
        const double slope = numArg(argAt(a, 16), 0.2);
        const double clamp = numArg(argAt(a, 17), -1.0);
        Tensor* ub = optionalTensor(argAt(a, 18), lb, "upBuf");
        Tensor* dX = requireTensor(argAt(a, 19), lb, "dX");
        Tensor* dB = optionalTensor(argAt(a, 20), lb, "dB");

        int64_t Hu = 0, Wu = 0, Ho = 0, Wo = 0;
        flreluArgs(lb, x, fu, fd, bias, N, C, H, W, up, down, padX0, padX1, padY0, padY1, Hu, Wu, Ho, Wo);
        needSameDtype(lb, "dY", dY, x);
        needElems(lb, "dY", dY, prod({N, C, Ho, Wo}));
        if (ub && !ub->empty()) {
            needSameDtype(lb, "upBuf", ub, x);
            needElems(lb, "upBuf", ub, prod({N, C, Hu, Wu}));
        }
        optElems(lb, "dB", dB, C, x);
        BROTENSOR_API_TRY
            Tensor none;
            const Tensor& upRef = (ub && !ub->empty()) ? *ub : none;
            brotensor::filtered_lrelu_backward(*dY, *x, *fu, *fd, bias, N, C, H, W, up, down,
                                               padX0, padX1, padY0, padY1, static_cast<float>(gain),
                                               static_cast<float>(slope), static_cast<float>(clamp),
                                               upRef, *dX, dB);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- deformable conv2d -------------------------------------------------
    b.def("deformConv2dForward", 21, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "deformConv2dForward";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        Tensor* off = requireTensor(argAt(a, 1), lb, "offset");
        Tensor* mask = optionalTensor(argAt(a, 2), lb, "mask");
        Tensor* w = requireTensor(argAt(a, 3), lb, "Wt");
        Tensor* bias = optionalTensor(argAt(a, 4), lb, "bias");
        const int32_t N = intArg(argAt(a, 5), 0);
        const int32_t Cin = intArg(argAt(a, 6), 0);
        const int32_t H = intArg(argAt(a, 7), 0);
        const int32_t W = intArg(argAt(a, 8), 0);
        const int32_t Cout = intArg(argAt(a, 9), 0);
        const int32_t kH = intArg(argAt(a, 10), 1);
        const int32_t kW = intArg(argAt(a, 11), 1);
        const int32_t sH = intArg(argAt(a, 12), 1);
        const int32_t sW = intArg(argAt(a, 13), 1);
        const int32_t pH = intArg(argAt(a, 14), 0);
        const int32_t pW = intArg(argAt(a, 15), 0);
        const int32_t dH = intArg(argAt(a, 16), 1);
        const int32_t dW = intArg(argAt(a, 17), 1);
        const int32_t groups = intArg(argAt(a, 18), 1);
        const int32_t deformGroups = intArg(argAt(a, 19), 1);
        Tensor* Y = requireTensor(argAt(a, 20), lb, "Y");

        needFloat(lb, "X", x);
        needSameDtype(lb, "offset", off, x);
        needSameDtype(lb, "Wt", w, x);
        if (N < 1 || Cin < 1 || H < 1 || W < 1 || Cout < 1 || kH < 1 || kW < 1 || sH < 1 || sW < 1 ||
            pH < 0 || pW < 0 || dH < 1 || dW < 1) {
            setError(std::string(lb) + ": dims, kernel, stride and dilation must be >= 1, padding >= 0");
        }
        if (groups < 1 || Cin % groups != 0 || Cout % groups != 0) {
            setError(std::string(lb) + ": groups must divide C_in and C_out");
        }
        if (deformGroups < 1 || Cin % deformGroups != 0) {
            setError(std::string(lb) + ": deformGroups must divide C_in");
        }
        const int64_t Ho = (static_cast<int64_t>(H) + 2 * pH - static_cast<int64_t>(dH) * (kH - 1) - 1) / sH + 1;
        const int64_t Wo = (static_cast<int64_t>(W) + 2 * pW - static_cast<int64_t>(dW) * (kW - 1) - 1) / sW + 1;
        needExtent(lb, "H_out", Ho);
        needExtent(lb, "W_out", Wo);
        needExtent(lb, "C_out*H_out*W_out", prod({Cout, Ho, Wo}));
        const int64_t taps = prod({deformGroups, kH, kW});
        needElems(lb, "X", x, prod({N, Cin, H, W}));
        needElems(lb, "offset", off, prod({N, 2, taps, Ho, Wo}));
        optElems(lb, "mask", mask, prod({N, taps, Ho, Wo}), x);
        needElems(lb, "Wt", w, prod({Cout, Cin / groups, kH, kW}));
        optElems(lb, "bias", bias, Cout, x);
        BROTENSOR_API_TRY
            brotensor::deform_conv2d_forward(*x, *off, mask, *w, bias, N, Cin, H, W, Cout, kH, kW,
                                             sH, sW, pH, pW, dH, dW, groups, deformGroups, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    // ---- pixel-shuffle upsample + unpatchify -------------------------------
    b.def("pixelShuffleUpsample2xForward", 7, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "pixelShuffleUpsample2xForward";
        Tensor* x = requireTensor(argAt(a, 0), lb, "X");
        const int32_t N = intArg(argAt(a, 1), 0);
        const int32_t Cin = intArg(argAt(a, 2), 0);
        const int32_t H = intArg(argAt(a, 3), 0);
        const int32_t W = intArg(argAt(a, 4), 0);
        const int32_t Cout = intArg(argAt(a, 5), 0);
        Tensor* Y = requireTensor(argAt(a, 6), lb, "Y");

        needFloat(lb, "X", x);
        if (N < 1 || Cin < 1 || H < 1 || W < 1 || Cout < 1 || (4 * static_cast<int64_t>(Cout)) % Cin != 0) {
            setError(std::string(lb) + ": dims must be >= 1 and C_in must divide 4*C_out");
        }
        needElems(lb, "X", x, prod({N, Cin, H, W}));
        needExtent(lb, "C_out*2H*2W", prod({Cout, 2 * int64_t(H), 2 * int64_t(W)}));
        BROTENSOR_API_TRY
            brotensor::pixel_shuffle_upsample_2x_forward(*x, N, Cin, H, W, Cout, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });

    b.def("patchUnpackForward", 8, [](bronze::Value, std::span<const bronze::Value> a) -> bronze::Value {
        constexpr const char* lb = "patchUnpackForward";
        Tensor* t = requireTensor(argAt(a, 0), lb, "tokens");
        const int32_t hp = intArg(argAt(a, 1), 0);
        const int32_t wp = intArg(argAt(a, 2), 0);
        const int32_t P = intArg(argAt(a, 3), 1);
        const int32_t Ctotal = intArg(argAt(a, 4), 0);
        const int32_t Ckeep = intArg(argAt(a, 5), Ctotal);
        const bool channelMajor = boolArg(argAt(a, 6), false);
        Tensor* Y = requireTensor(argAt(a, 7), lb, "Y");

        needFloat(lb, "tokens", t);
        if (hp < 1 || wp < 1 || P < 1 || Ctotal < 1 || Ckeep < 1 || Ckeep > Ctotal) {
            setError(std::string(lb) + ": hp, wp, P, C_total must be >= 1 and 1 <= C_keep <= C_total");
        }
        const int64_t rowWidth = prod({P, P, Ctotal});
        if (t->cols != rowWidth || t->rows < static_cast<int64_t>(hp) * wp) {
            setError(std::string(lb) + ": tokens must be (hp*wp, P*P*C_total) = (" +
                     std::to_string(int64_t(hp) * wp) + ", " + std::to_string(rowWidth) + ")");
        }
        needExtent(lb, "C_keep*(hp*P)*(wp*P)", prod({Ckeep, hp, P, wp, P}));
        BROTENSOR_API_TRY
            brotensor::patch_unpack_forward(*t, hp, wp, P, Ctotal, Ckeep, channelMajor, *Y);
        BROTENSOR_API_CATCH(lb)
        return ev::undefined();
    });
}

} // namespace brotensor::api
