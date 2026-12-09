// StyleGAN3's fused filtered_lrelu on every GPU backend: the polyphase
// up-FIR, bias, leaky ReLU, gain and clamp into a shared-memory tile, then the
// dense down-FIR, in one kernel a 16x16 output tile (MirKind::FilteredLrelu
// op 2) after two small kernels reorder the filters into polyphase form (ops 0
// and 1). Shapes the kernel does not take (filters too large for the device's
// shared memory, more than 65535 images x channels, cached intermediates
// asked for) and the backward run the composite (upfirdn2d + bias_act).
// Kernels: src/kernels/mir_filtered_lrelu.cpp.

#include "common.h"
#include "ops.h"

namespace brotensor {

void filtered_lrelu_forward_composite(const Tensor& X, const Tensor& fu, const Tensor& fd, const Tensor* b, int N,
                                      int C, int H, int W, int up, int down, int pad_x0, int pad_x1, int pad_y0,
                                      int pad_y1, float gain, float slope, float clamp, Tensor& up_buf,
                                      Tensor& act_buf, Tensor& Y);
void filtered_lrelu_backward_composite(const Tensor& dY, const Tensor& X, const Tensor& fu, const Tensor& fd,
                                       const Tensor* b, int N, int C, int H, int W, int up, int down, int pad_x0,
                                       int pad_x1, int pad_y0, int pad_y1, float gain, float slope, float clamp,
                                       const Tensor& up_buf, Tensor& dX, Tensor* dB);

namespace gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

constexpr int kTileH = 16;
constexpr int kTileW = 16;

struct Plan {
    int fuH = 0, fuW = 0, fdH = 0, fdW = 0;
    int Huo = 0, Wuo = 0, Hout = 0, Wout = 0;
    int JyMax = 0, JxMax = 0;
    bool supported = false;
};

// The output geometry, and whether the fused kernel takes the shape: its
// activation tile ((16 - 1) down + fd) squared, in X's dtype, must fit the
// device's shared memory and every packed size must fit a byte.
Plan plan(const Tensor& X, const Tensor& fu, const Tensor& fd, const Tensor* b, int N, int C, int H, int W, int up,
          int down, int pad_x0, int pad_x1, int pad_y0, int pad_y1, const Tensor& up_buf, const Tensor& act_buf) {
    Plan p;
    p.fuH = fu.rows;
    p.fuW = fu.cols;
    p.fdH = fd.rows;
    p.fdW = fd.cols;
    p.Huo = H * up + pad_y0 + pad_y1 - p.fuH + 1;
    p.Wuo = W * up + pad_x0 + pad_x1 - p.fuW + 1;
    p.Hout = down >= 1 ? (p.Huo - p.fdH) / down + 1 : 0;
    p.Wout = down >= 1 ? (p.Wuo - p.fdW) / down + 1 : 0;
    p.JyMax = up >= 1 ? (p.fuH + up - 1) / up : 0;
    p.JxMax = up >= 1 ? (p.fuW + up - 1) / up : 0;
    const std::size_t tile = static_cast<std::size_t>((kTileH - 1) * down + p.fdH) *
                             static_cast<std::size_t>((kTileW - 1) * down + p.fdW) * dtype_size_bytes(X.dtype);
    const bool byte_sizes = up >= 1 && up < 256 && down >= 1 && down < 256 && p.JyMax >= 1 && p.JyMax < 256 &&
                            p.JxMax >= 1 && p.JxMax < 256 && p.fdH >= 1 && p.fdH < 256 && p.fdW >= 1 && p.fdW < 256;
    p.supported = up_buf.data == nullptr && act_buf.data == nullptr && is_float(X.dtype) && fu.dtype == X.dtype &&
                  fd.dtype == X.dtype && (!b || b->dtype == X.dtype) && p.Huo > 0 && p.Wuo > 0 && p.Hout > 0 &&
                  p.Wout > 0 && byte_sizes && tile <= caps(X.device).shared_bytes &&
                  static_cast<long long>(N) * C <= 65535;
    return p;
}

void filtered_lrelu_forward(const Tensor& X, const Tensor& fu, const Tensor& fd, const Tensor* b, int N, int C, int H,
                            int W, int up, int down, int pad_x0, int pad_x1, int pad_y0, int pad_y1, float gain,
                            float slope, float clamp, Tensor& up_buf, Tensor& act_buf, Tensor& Y) {
    const char* op = "filtered_lrelu_forward";
    const Plan p = plan(X, fu, fd, b, N, C, H, W, up, down, pad_x0, pad_x1, pad_y0, pad_y1, up_buf, act_buf);
    if (!p.supported) {
        filtered_lrelu_forward_composite(X, fu, fd, b, N, C, H, W, up, down, pad_x0, pad_x1, pad_y0, pad_y1, gain,
                                         slope, clamp, up_buf, act_buf, Y);
        return;
    }
    if (X.rows != N || X.cols != C * H * W) fail(op, "X shape mismatch");
    Y.device = X.device;
    ensure(Y, N, C * p.Hout * p.Wout, X.dtype);
    if (N == 0) return;

    const Device dev = X.device;
    const Dtype dt = X.dtype;
    const int nu = up * up * p.JyMax * p.JxMax;
    const int nd = p.fdH * p.fdW;
    Tensor poly_u = Tensor::empty_on(dev, 1, nu, dt);
    Tensor poly_d = Tensor::empty_on(dev, 1, nd, dt);
    launch_args(launch_1d(op, dev, MirKey{MirKind::FilteredLrelu, 0u, dt}, static_cast<std::uint32_t>((nu + 127) / 128)),
                {fu.data, poly_u.data}, {p.fuH, p.fuW, up, p.JyMax, p.JxMax});
    launch_args(launch_1d(op, dev, MirKey{MirKind::FilteredLrelu, 1u, dt}, static_cast<std::uint32_t>((nd + 127) / 128)),
                {fd.data, poly_d.data}, {p.fdH, p.fdW});

    const bool has_bias = b != nullptr && b->data != nullptr;
    const std::uint8_t flags = static_cast<std::uint8_t>((has_bias ? 1u : 0u) | (clamp >= 0.0f ? 2u : 0u));
    const std::uint64_t aux = (static_cast<std::uint64_t>(up) & 0xffu) | ((static_cast<std::uint64_t>(down) & 0xffu) << 8) |
                              ((static_cast<std::uint64_t>(p.JyMax) & 0xffu) << 16) |
                              ((static_cast<std::uint64_t>(p.JxMax) & 0xffu) << 24) |
                              ((static_cast<std::uint64_t>(p.fdH) & 0xffu) << 32) |
                              ((static_cast<std::uint64_t>(p.fdW) & 0xffu) << 40);
    Launch l = launch_1d(op, dev, MirKey{MirKind::FilteredLrelu, 2u, dt, dt, 1u, dt, flags, aux},
                         static_cast<std::uint32_t>((p.Wout + kTileW - 1) / kTileW));
    l.grid.y = static_cast<std::uint32_t>((p.Hout + kTileH - 1) / kTileH);
    l.grid.z = static_cast<std::uint32_t>(N) * static_cast<std::uint32_t>(C);
    launch_args(l, {X.data, poly_u.data, poly_d.data, has_bias ? b->data : nullptr, Y.data},
                {C, H, W, p.Hout, p.Wout, pad_x0, pad_y0},
                {static_cast<float>(up) * static_cast<float>(up), gain, slope, clamp});
}

void filtered_lrelu_backward(const Tensor& dY, const Tensor& X, const Tensor& fu, const Tensor& fd, const Tensor* b,
                             int N, int C, int H, int W, int up, int down, int pad_x0, int pad_x1, int pad_y0,
                             int pad_y1, float gain, float slope, float clamp, const Tensor& up_buf, Tensor& dX,
                             Tensor* dB) {
    filtered_lrelu_backward_composite(dY, X, fu, fd, b, N, C, H, W, up, down, pad_x0, pad_x1, pad_y0, pad_y1, gain,
                                      slope, clamp, up_buf, dX, dB);
}

}  // namespace

void fill_vtable_filtered_lrelu(detail::OpsVTable& v) {
    fill(v.filtered_lrelu_forward, &filtered_lrelu_forward);
    fill(v.filtered_lrelu_backward, &filtered_lrelu_backward);
}

}  // namespace gpu
}  // namespace brotensor
