// Quantised-weight ops written once over gpu::quant_linear (quant.h): the GGUF
// formats (Q8_0, Q4_K, Q6_K: GEMV, batched linear, dequantise), the INT8
// W8A16 linear, matmul and convolutions, and the per-row INT8 / FP8 E4M3
// family (quantize_rows, dequantize_rows, linear_forward_batched_wq_ex with
// the linear epilogues). FP32 accumulation throughout; outputs resized.

#include "common.h"
#include "conv.h"
#include "ops.h"
#include "quant.h"

#include <brotensor/detail/dispatch.h>
#include <brotensor/ops/linear.h>

#include <algorithm>
#include <string>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

bool byte_fmt(int fmt) { return fmt == QF_INT8 || fmt == QF_FP8 || fmt == QF_FP8_E5M2; }

std::uint64_t cdiv(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

const void* at(const void* p, std::size_t bytes) { return static_cast<const char*>(p) + bytes; }
void* at(void* p, std::size_t bytes) { return static_cast<char*>(p) + bytes; }

// GemvQ's lanes per W row, items in flight per lane, W rows per lane group and
// pinned subgroup width. Byte formats and Q8_0 stream long rows (K >= 4096)
// one row a group with four items in flight. CUDA keeps one row a pair of
// warps for short rows too (two rows a warp put a 1024-row projection on 64
// blocks, half an RTX 4090); Vulkan (measured on the Radeon 8060S, wave64)
// and Metal put two short rows on a group with two items in flight.
struct GemvCfg {
    std::uint32_t lpr, unr, nr, sg;
};

GemvCfg gemv_cfg(Device dev, int fmt, int k, int mb) {
    const bool bytes = byte_fmt(fmt) || fmt == QF_Q8_0;
    const std::uint64_t items = static_cast<std::uint64_t>(k) / (bytes ? 16u : 32u);
    GemvCfg c{32u, 1u, 1u, 0u};
    if (bytes) {
        if (k >= 4096) c = {dev.type == DeviceType::Metal ? 32u : 64u, 4u, 1u, 0u};
        else if (dev.type == DeviceType::CUDA) c = {64u, 1u, 1u, 0u};
        else c = {32u, 2u, 2u, 0u};
    } else if (fmt == QF_Q4K) {
        c = {32u, 1u, 4u, 0u};
    } else {
        c = {32u, 1u, mb >= 8 ? 4u : 2u, 0u};
    }
    if (items < 32u) c.lpr = 16u;
    if (dev.type == DeviceType::VULKAN) {
        // wave64 where the device can pin it, else wave32.
        const Caps cp = caps(dev);
        if (cp.min_subgroup != cp.max_subgroup) {
            if (cp.min_subgroup <= 64u && cp.max_subgroup >= 64u) c.sg = 64u;
            else if (cp.min_subgroup <= 32u && cp.max_subgroup >= 32u) c.sg = 32u;
        }
    }
    return c;
}

bool glu(int epi) { return epi == EPI_GEGLU || epi == EPI_SWIGLU; }

// Up to 8 rows of X (mb) against every W row.
void gemv(const QuantLinear& q, const void* x, int mb, int ldx, void* y, bool vec) {
    GemvCfg c = gemv_cfg(q.dev, q.fmt, q.k, mb);
    // A GLU pair (gate, up) is two consecutive logical rows of one lane group.
    if (glu(q.epi) && c.nr < 2u) c.nr = 2u;
    const std::uint32_t op = (static_cast<std::uint32_t>(q.fmt) & 0x0fu) |
                             ((static_cast<std::uint32_t>(mb) & 0x0fu) << 4) | ((c.unr & 0x0fu) << 8) |
                             ((c.nr & 0x0fu) << 12) | ((static_cast<std::uint32_t>(q.act) & 0x0fu) << 16) |
                             ((static_cast<std::uint32_t>(q.epi) & 0x0fu) << 20);
    const std::uint8_t flags = static_cast<std::uint8_t>((vec ? 1u : 0u) | (q.bias ? 2u : 0u));
    Launch l;
    l.op = q.op;
    l.dev = q.dev;
    l.key = {MirKind::GemvQ, op, q.dt, Dtype::FP32, static_cast<std::uint8_t>(c.lpr), Dtype::FP32, flags};
    l.subgroup = c.sg;
    const std::uint64_t groups = cdiv(static_cast<std::uint64_t>(q.rows), 256u / c.lpr * c.nr);
    l.grid.x = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(groups, 1u, 65535u));
    l.grid.y = static_cast<std::uint32_t>(cdiv(groups, l.grid.x));
    // The quantised rows (and a byte format's row scales) dominate; X is read
    // once and Y written.
    const double rows = q.rows, k = q.k;
    l.bytes = rows * q.rowbytes + (q.scale ? 4.0 * rows : 0.0) + 2.0 * mb * (k + rows);
    l.flops = 2.0 * mb * rows * k;
    launch(l, {x, q.w, static_cast<const void*>(y), q.bias, q.scale, q.rows, q.k, ldx, q.ldy,
               static_cast<std::int32_t>(q.rowbytes)});
}

void gemv_rows(const QuantLinear& q) {
    const bool vec = !byte_fmt(q.fmt) || (q.k % 16 == 0 && addr(q.w) % 16 == 0);
    const void* x = q.x;
    int ldx = q.ldx;
    Tensor xa;
    // The vector paths read X in 16-byte words; a view that is not aligned is
    // copied (B x K elements, small next to W).
    if (vec && (addr(x) % 16 != 0 || ldx % 8 != 0)) {
        xa = Tensor::empty_on(q.dev, q.b, q.k, q.dt);
        copy_2d(q.op, q.dev, xa.data, q.k, x, ldx, q.k, q.b, 2);
        x = xa.data;
        ldx = q.k;
    }
    for (int m0 = 0; m0 < q.b; m0 += 8) {
        const int mb = std::min(8, q.b - m0);
        gemv(q, at(x, std::size_t(m0) * ldx * 2u), mb, ldx, at(q.y, std::size_t(m0) * q.ldy * 2u), vec);
    }
}

}  // namespace

QuantLinear quant_weight(const Tensor& W, const Tensor* scales, const char* op) {
    QuantLinear q;
    q.op = op;
    q.dev = W.device;
    switch (W.dtype) {
        case Dtype::INT8: q.fmt = QF_INT8; break;
        case Dtype::FP8_E4M3: q.fmt = QF_FP8; break;
        case Dtype::FP8_E5M2: q.fmt = QF_FP8_E5M2; break;
        case Dtype::Q4_0: q.fmt = QF_Q4_0; break;
        case Dtype::Q5_0: q.fmt = QF_Q5_0; break;
        case Dtype::Q8_0: q.fmt = QF_Q8_0; break;
        case Dtype::Q4_K: q.fmt = QF_Q4K; break;
        case Dtype::Q5_K: q.fmt = QF_Q5K; break;
        case Dtype::Q6_K: q.fmt = QF_Q6K; break;
        default: fail(op, "W must be INT8, FP8_E4M3, FP8_E5M2, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K or Q6_K");
    }
    need(op, W.rows > 0 && W.cols > 0, "W has a non-positive shape");
    q.rows = W.rows;
    q.k = W.cols;
    q.w = W.data;
    if (byte_fmt(q.fmt)) {
        need(op, scales != nullptr && scales->dtype == Dtype::FP32, "scales must be FP32");
        const long long s_numel = static_cast<long long>(scales->rows) * scales->cols;
        if (s_numel == 1) {
            q.scale_mode = 1;
        } else if (s_numel == W.rows && (scales->rows == W.rows || scales->cols == W.rows)) {
            q.scale_mode = 0;
        } else if (scales->rows >= 1 && scales->cols >= 1 && scales->rows <= W.rows && scales->cols <= W.cols) {
            // 2D block-scaled (e.g. 128x128 FP8): infer block_r, block_k from ceiling division.
            const int br = (W.rows + scales->rows - 1) / scales->rows;
            const int bk = (W.cols + scales->cols - 1) / scales->cols;
            if ((W.rows + br - 1) / br != scales->rows || (W.cols + bk - 1) / bk != scales->cols ||
                br <= 0 || bk <= 0 || br > 65535 || bk > 65535) {
                fail(op, "scales shape does not match per-row, scalar, or valid 2D block scaling");
            }
            q.scale_mode = 2;
            q.block_r = static_cast<std::uint16_t>(br);
            q.block_k = static_cast<std::uint16_t>(bk);
        } else {
            fail(op, "scales shape must be (out,1), (1,1), or 2D block grid");
        }
        q.scale = scales->data;
        q.rowbytes = static_cast<std::uint32_t>(W.cols);
    } else {
        const int blk = dtype_block_size(W.dtype);
        if (W.cols % blk != 0) fail(op, "W.cols must be a multiple of " + std::to_string(blk));
        q.rowbytes = static_cast<std::uint32_t>(W.cols / blk * dtype_block_bytes(W.dtype));
        // Q4_K / Q5_K are read in 16-byte words; Q4_0 / Q5_0 / Q8_0 / Q6_K in 2-byte ones.
        const bool need16 = (q.fmt == QF_Q4K || q.fmt == QF_Q5K);
        need(op, need16 ? addr(q.w) % 16 == 0 : addr(q.w) % 2 == 0, "W is not aligned for its block format");
    }
    if (static_cast<std::uint64_t>(q.rowbytes) * q.rows > 0xffffffffULL) fail(op, "W larger than 4 GiB");
    return q;
}

void dequant(const QuantLinear& q, void* y, Dtype out_dt) {
    // 8-element chunks when rows are whole chunks (always for GGUF); single
    // elements for byte-format rows of any other length or non-8-aligned block_k.
    const bool block_ok = (q.scale_mode != 2) || (q.block_k % 8 == 0);
    const bool vec = block_ok && q.k % 8 == 0 && (!byte_fmt(q.fmt) || addr(q.w) % 8 == 0);
    const std::uint64_t total = std::uint64_t(q.rows) * (vec ? q.k / 8 : q.k);
    const std::uint8_t flags = static_cast<std::uint8_t>((vec ? 1u : 0u) | ((q.scale_mode & 3u) << 1));
    const std::int32_t rb_or_blk = (q.scale_mode == 2)
        ? static_cast<std::int32_t>((static_cast<std::uint32_t>(q.block_r) << 16) | q.block_k)
        : static_cast<std::int32_t>(q.rowbytes);
    Launch l = launch_1d(q.op, q.dev,
                         {MirKind::Dequant, static_cast<std::uint32_t>(q.fmt), out_dt, Dtype::FP32, 1,
                          Dtype::FP32, flags},
                         static_cast<std::uint32_t>(std::clamp<std::uint64_t>((total + 255u) / 256u, 1u, 65535u)),
                         double(q.rows) * (q.rowbytes + double(dtype_size_bytes(out_dt)) * q.k));
    launch(l, {q.w, static_cast<const void*>(y), q.scale, q.rows, q.k, rb_or_blk});
}

void quant_linear(const QuantLinear& q) {
    if (q.dt != Dtype::FP16 && q.dt != Dtype::BF16) fail(q.op, "activations must be FP16 or BF16");
    if (q.b <= 0 || q.rows == 0) return;
    if (glu(q.epi) && q.rows % 2 != 0) fail(q.op, "a GLU epilogue needs an even number of weight rows");
    const bool gemvq_ok = (q.scale_mode == 0) &&
                          (q.fmt == QF_INT8 || q.fmt == QF_FP8 || q.fmt == QF_Q8_0 || q.fmt == QF_Q4K || q.fmt == QF_Q6K);
    if (gemvq_ok) {
        if (const QuantFn fn = quant_entry(q.dev); fn && fn(q)) return;
        // BF16 activations stay on the GEMV: the dense fallback would round the
        // FP16 weight copy to BF16 (2^-8 per weight).
        if (q.b <= 8 || q.dt == Dtype::BF16) {
            gemv_rows(q);
            return;
        }
    }
    const Dtype wd = q.dt;
    Tensor w_dense = Tensor::empty_on(q.dev, q.rows, q.k, wd);
    dequant(q, w_dense.data, wd);
    Gemm g;
    g.op = q.op;
    g.dev = q.dev;
    g.a = q.x;
    g.b = w_dense.data;
    g.c = q.y;
    g.bias = q.bias;
    g.da = g.db = g.dc = wd;
    g.m = q.b;
    g.n = q.rows;
    g.k = q.k;
    g.lda = q.ldx;
    g.ldb = q.k;
    g.ldc = q.ldy;
    g.act = q.act;
    g.epi = q.epi;
    gemm(g);
}

namespace {

// ─── GGUF ───────────────────────────────────────────────────────────────────

const char* gguf_name(Dtype dt) { return dt == Dtype::Q8_0 ? "Q8_0" : dt == Dtype::Q4_K ? "Q4_K" : "Q6_K"; }

QuantLinear gguf_weight(const Tensor& W, Dtype want, const char* op) {
    if (W.dtype != want) fail(op, std::string("W must be Dtype::") + gguf_name(want));
    return quant_weight(W, nullptr, op);
}

void dequant_op(const Tensor& Wq, Tensor& W16, Dtype want, const char* op) {
    const QuantLinear q = gguf_weight(Wq, want, op);
    W16.device = Wq.device;
    ensure(W16, q.rows, q.k, Dtype::FP16);
    dequant(q, W16.data);
}

const void* fp16_bias(const Tensor* bias, int out, bool batched, const char* op) {
    if (!bias || bias->size() == 0) return nullptr;
    need(op, bias->dtype == Dtype::FP16, "bias must be FP16");
    const bool ok = (bias->rows == out && bias->cols == 1) || (batched && bias->rows == 1 && bias->cols == out);
    need(op, ok, batched ? "bias shape must be (out,1) or (1,out)" : "bias shape must be (out, 1)");
    return bias->data;
}

void gguf_linear(const Tensor& Wq, const Tensor* bias, const Tensor& X, Tensor& Y, Dtype want, bool batched,
                 const char* op) {
    QuantLinear q = gguf_weight(Wq, want, op);
    need(op, X.dtype == Dtype::FP16, batched ? "X must be FP16" : "x must be FP16");
    if (batched) need(op, X.cols == q.k, "shape mismatch (W.cols != X.cols)");
    else need(op, X.rows == q.k && X.cols == 1, "x shape must be (in, 1)");
    q.bias = fp16_bias(bias, q.rows, batched, op);
    const int B = batched ? X.rows : 1;
    Y.device = X.device;
    if (batched) ensure(Y, B, q.rows, Dtype::FP16);
    else ensure(Y, q.rows, 1, Dtype::FP16);
    q.x = X.data;
    q.dt = Dtype::FP16;
    q.b = B;
    q.ldx = q.k;
    q.y = Y.data;
    q.ldy = q.rows;
    quant_linear(q);
}

void dequant_q4k_to_fp16(const Tensor& W, Tensor& Y) { dequant_op(W, Y, Dtype::Q4_K, "dequant_q4k_to_fp16"); }
void dequant_q8_0_to_fp16(const Tensor& W, Tensor& Y) { dequant_op(W, Y, Dtype::Q8_0, "dequant_q8_0_to_fp16"); }
void dequant_q6k_to_fp16(const Tensor& W, Tensor& Y) { dequant_op(W, Y, Dtype::Q6_K, "dequant_q6k_to_fp16"); }
void dequant_gguf_to_fp16(const Tensor& W, Tensor& Y) {
    if (W.dtype != Dtype::Q4_0 && W.dtype != Dtype::Q5_0 && W.dtype != Dtype::Q8_0 &&
        W.dtype != Dtype::Q4_K && W.dtype != Dtype::Q5_K && W.dtype != Dtype::Q6_K) {
        fail("dequant_gguf_to_fp16", "W must be Q4_0, Q5_0, Q8_0, Q4_K, Q5_K or Q6_K");
    }
    const QuantLinear q = quant_weight(W, nullptr, "dequant_gguf_to_fp16");
    Y.device = W.device;
    ensure(Y, q.rows, q.k, Dtype::FP16);
    dequant(q, Y.data, Dtype::FP16);
}
void linear_forward_batched_gguf_fp16(const Tensor& W, const Tensor* b, const Tensor& X, Tensor& Y) {
    constexpr const char* op = "linear_forward_batched_gguf_fp16";
    if (W.dtype != Dtype::Q4_0 && W.dtype != Dtype::Q5_0 && W.dtype != Dtype::Q8_0 &&
        W.dtype != Dtype::Q4_K && W.dtype != Dtype::Q5_K && W.dtype != Dtype::Q6_K) {
        fail(op, "W must be Q4_0, Q5_0, Q8_0, Q4_K, Q5_K or Q6_K");
    }
    QuantLinear q = quant_weight(W, nullptr, op);
    need(op, X.dtype == Dtype::FP16 || X.dtype == Dtype::BF16, "X must be FP16 or BF16");
    need(op, X.cols == q.k, "shape mismatch (W.cols != X.cols)");
    if (b && b->size() > 0) {
        need(op, b->dtype == X.dtype && b->size() == q.rows, "bias dtype/size mismatch");
        q.bias = b->data;
    }
    Y.device = X.device;
    ensure(Y, X.rows, q.rows, X.dtype);
    q.x = X.data;
    q.dt = X.dtype;
    q.b = X.rows;
    q.ldx = q.k;
    q.y = Y.data;
    q.ldy = q.rows;
    quant_linear(q);
}
void linear_forward_q4k_fp16(const Tensor& W, const Tensor* b, const Tensor& x, Tensor& y) {
    gguf_linear(W, b, x, y, Dtype::Q4_K, false, "linear_forward_q4k_fp16");
}
void linear_forward_q8_0_fp16(const Tensor& W, const Tensor* b, const Tensor& x, Tensor& y) {
    gguf_linear(W, b, x, y, Dtype::Q8_0, false, "linear_forward_q8_0_fp16");
}
void linear_forward_q6k_fp16(const Tensor& W, const Tensor* b, const Tensor& x, Tensor& y) {
    gguf_linear(W, b, x, y, Dtype::Q6_K, false, "linear_forward_q6k_fp16");
}
void linear_forward_batched_q4k_fp16(const Tensor& W, const Tensor* b, const Tensor& X, Tensor& Y) {
    gguf_linear(W, b, X, Y, Dtype::Q4_K, true, "linear_forward_batched_q4k_fp16");
}
void linear_forward_batched_q8_0_fp16(const Tensor& W, const Tensor* b, const Tensor& X, Tensor& Y) {
    gguf_linear(W, b, X, Y, Dtype::Q8_0, true, "linear_forward_batched_q8_0_fp16");
}
void linear_forward_batched_q6k_fp16(const Tensor& W, const Tensor* b, const Tensor& X, Tensor& Y) {
    gguf_linear(W, b, X, Y, Dtype::Q6_K, true, "linear_forward_batched_q6k_fp16");
}

// ─── INT8 (W8A16) ───────────────────────────────────────────────────────────

void linear_forward_batched_int8w_fp16(const Tensor& W, const Tensor& scales, const Tensor* bias, const Tensor& X,
                                       Tensor& Y) {
    const char* op = "linear_forward_batched_int8w_fp16";
    need(op, W.dtype == Dtype::INT8, "W must be INT8");
    QuantLinear q = quant_weight(W, &scales, op);
    need(op, X.dtype == Dtype::FP16 || X.dtype == Dtype::BF16, "X must be FP16 or BF16");
    need(op, X.cols == q.k, "shape mismatch (W.cols != X.cols)");
    if (bias && bias->size() > 0) {
        need(op, bias->dtype == X.dtype, "bias dtype must match X");
        need(op, bias->size() == q.rows, "bias must have out elements");
        q.bias = bias->data;
    }
    Y.device = X.device;
    ensure(Y, X.rows, q.rows, X.dtype);
    q.x = X.data;
    q.dt = X.dtype;
    q.b = X.rows;
    q.ldx = q.k;
    q.y = Y.data;
    q.ldy = q.rows;
    quant_linear(q);
}

// Y(M, Nb) = dequant(W)(M, K) X(K, Nb), FP32 accumulation.
void matmul_int8w_fp16(const Tensor& W, const Tensor& scales, const Tensor& X, Tensor& Y) {
    const char* op = "matmul_int8w_fp16";
    need(op, W.dtype == Dtype::INT8, "W_int8 must be INT8");
    need(op, X.dtype == Dtype::FP16, "X must be FP16");
    const QuantLinear q = quant_weight(W, &scales, op);
    need(op, X.rows == q.k, "K mismatch (W.cols != X.rows)");
    const int Nb = X.cols;
    Y.device = X.device;
    ensure(Y, q.rows, Nb, Dtype::FP16);
    if (Nb == 0) return;
    need(op, (Nb + 15) / 16 <= 65535 && (q.rows + 15) / 16 <= 65535, "matrix too large for one dispatch");
    Launch l = launch_1d(op, X.device, {MirKind::Int8QuantAux, 0u, Dtype::FP16},
                         static_cast<std::uint32_t>((Nb + 15) / 16));
    l.grid.y = static_cast<std::uint32_t>((q.rows + 15) / 16);
    l.flops = 2.0 * q.rows * Nb * q.k;
    launch(l, {q.w, q.scale, X.data, static_cast<const void*>(Y.data), q.rows, Nb, q.k});
}

}  // namespace

void conv2d_int8w_fp16_forward(const Tensor& X, const Tensor& W, const Tensor& scales, const Tensor* bias, int N,
                               int C_in, int H, int Wd, int C_out, int kH, int kW, int stride_h, int stride_w,
                               int pad_h, int pad_w, int dil_h, int dil_w, int groups, Tensor& Y) {
    const char* op = "conv2d_int8w_fp16_forward";
    need(op, X.dtype == Dtype::FP16, "X must be FP16");
    need(op, W.dtype == Dtype::INT8, "W must be INT8");
    need(op, scales.dtype == Dtype::FP32, "scales must be FP32");
    need(op, !bias || bias->dtype == Dtype::FP16, "bias must be FP16");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >=1 and divide both C_in and C_out");
    need(op, N >= 0 && C_in > 0 && H > 0 && Wd > 0 && C_out > 0, "bad dimension");
    need(op, kH >= 1 && kW >= 1 && stride_h >= 1 && stride_w >= 1 && dil_h >= 1 && dil_w >= 1 && pad_h >= 0 &&
                 pad_w >= 0,
         "kernel, stride and dilation must be >= 1 and padding >= 0");
    need(op, W.rows == C_out && W.cols == C_in / groups * kH * kW, "W shape mismatch");
    need(op, scales.rows == C_out && scales.cols == 1, "scales shape mismatch");
    need(op, !bias || bias->size() == C_out, "bias must have C_out elements");
    need(op, X.size() >= static_cast<long long>(N) * C_in * H * Wd, "X is smaller than N*C_in*H*W");
    const int Ho = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    const int Wo = (Wd + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
    need(op, Ho > 0 && Wo > 0, "non-positive output shape");
    const long long out_cols = static_cast<long long>(C_out) * Ho * Wo;
    need(op, out_cols <= 0x7fffffffLL, "output too large");
    Y.device = X.device;
    ensure(Y, N, static_cast<int>(out_cols), Dtype::FP16);
    if (N == 0) return;
    Conv2d p;
    p.op = op;
    p.dev = X.device;
    p.dt = Dtype::FP16;
    p.x = X.data; p.w = W.data; p.y = Y.data; p.bias = (bias && bias->size() > 0) ? bias->data : nullptr;
    p.scale = scales.data;
    p.n = N; p.cin = C_in; p.h = H; p.wd = Wd; p.cout = C_out; p.kh = kH; p.kw = kW;
    p.sh = stride_h; p.sw = stride_w; p.ph = pad_h; p.pw = pad_w; p.dh = dil_h; p.dw = dil_w;
    p.groups = groups;
    conv2d(p);
}

namespace {

void conv3d_int8w_fp16_forward(const Tensor& X, const Tensor& W, const Tensor& scales, const Tensor* bias, int N,
                               int C_in, int T, int H, int Wd, int C_out, int kT, int kH, int kW, int stride_t,
                               int stride_h, int stride_w, int pad_t, int pad_h, int pad_w, int dil_t, int dil_h,
                               int dil_w, int groups, Tensor& Y) {
    const char* op = "conv3d_int8w_fp16_forward";
    need(op, X.dtype == Dtype::FP16, "X must be FP16");
    need(op, W.dtype == Dtype::INT8, "W must be INT8");
    need(op, !bias || bias->dtype == Dtype::FP16, "bias must be FP16");
    need(op, groups >= 1 && C_in % groups == 0 && C_out % groups == 0,
         "groups must be >= 1 and divide both C_in and C_out");
    const long long K = static_cast<long long>(C_in / groups) * kT * kH * kW;
    need(op, W.rows == C_out && W.cols == K, "W shape must be (C_out, (C_in/groups)*kT*kH*kW)");
    QuantLinear q = quant_weight(W, &scales, op);
    if (groups == 1 && kT == T && kH == H && kW == Wd && pad_t == 0 && pad_h == 0 && pad_w == 0) {
        // The patch embedding (kernel = whole input): one quantised linear.
        need(op, X.size() >= static_cast<long long>(N) * K, "X is smaller than N*C_in*T*H*W");
        need(op, !bias || bias->size() == C_out, "bias must have C_out elements");
        Y.device = X.device;
        ensure(Y, N, C_out, Dtype::FP16);
        if (N == 0) return;
        q.x = X.data;
        q.dt = Dtype::FP16;
        q.b = N;
        q.ldx = static_cast<int>(K);
        q.bias = (bias && bias->size() > 0) ? bias->data : nullptr;
        q.y = Y.data;
        q.ldy = C_out;
        quant_linear(q);
        return;
    }
    // Any other geometry: the FP16 convolution on a copy of the (small) weight.
    Tensor W16 = Tensor::empty_on(X.device, C_out, static_cast<int>(K), Dtype::FP16);
    dequant(q, W16.data);
    conv3d_forward(X, W16, bias, N, C_in, T, H, Wd, C_out, kT, kH, kW, stride_t, stride_h, stride_w, pad_t, pad_h,
                   pad_w, dil_t, dil_h, dil_w, groups, Y);
}

// ─── per-row INT8 / FP8 E4M3 (quantize_rows family) ─────────────────────────

void quantize_rows(const Tensor& W, Dtype fmt, Tensor& Wq, Tensor& scales) {
    constexpr const char* op = "quantize_rows";
    if (fmt != Dtype::INT8 && fmt != Dtype::FP8_E4M3) fail(op, "fmt must be INT8 or FP8_E4M3");
    if (!is_float(W.dtype)) fail(op, "W must be FP16, BF16 or FP32");
    const int N = W.rows, K = W.cols;
    count32(W, op);
    Wq.device = W.device;
    scales.device = W.device;
    ensure(Wq, N, K, fmt);
    ensure(scales, N, 1, Dtype::FP32);
    if (N == 0 || K == 0) return;
    Launch l = launch_1d(op, W.device,
                         {MirKind::WqRows, 0u, W.dtype, Dtype::FP32, 1, Dtype::FP32,
                          static_cast<std::uint8_t>(fmt == Dtype::FP8_E4M3 ? 1u : 0u)},
                         static_cast<std::uint32_t>(std::min(N, 65535)));
    l.grid.y = static_cast<std::uint32_t>(cdiv(N, l.grid.x));
    launch(l, {W.data, static_cast<const void*>(Wq.data), static_cast<const void*>(scales.data), N, K});
}

void dequantize_rows(const Tensor& Wq, const Tensor& scales, Dtype out, Tensor& W) {
    constexpr const char* op = "dequantize_rows";
    if (!is_float(out)) fail(op, "out must be FP16, BF16 or FP32");
    if (Wq.dtype != Dtype::INT8 && Wq.dtype != Dtype::FP8_E4M3 && Wq.dtype != Dtype::FP8_E5M2) {
        fail(op, "Wq must be INT8, FP8_E4M3 or FP8_E5M2");
    }
    QuantLinear q = quant_weight(Wq, &scales, op);
    const std::uint32_t n = count32(Wq, op);
    W.device = Wq.device;
    ensure(W, q.rows, q.k, out);
    if (n == 0) return;
    if (q.scale_mode == 0 && (Wq.dtype == Dtype::INT8 || Wq.dtype == Dtype::FP8_E4M3)) {
        Launch l = launch_1d(op, Wq.device,
                             {MirKind::WqRows, 1u, out, Dtype::FP32, 1, Dtype::FP32,
                              static_cast<std::uint8_t>(Wq.dtype == Dtype::FP8_E4M3 ? 1u : 0u)},
                             static_cast<std::uint32_t>(std::clamp<std::uint64_t>((n + 255u) / 256u, 1u, 65535u)));
        launch(l, {static_cast<const void*>(W.data), Wq.data, scales.data, q.rows, q.k});
        return;
    }
    dequant(q, W.data, out);
}

void linear_forward_batched_wq_ex(const Tensor& Wq, const Tensor& scales, const Tensor* bias, const Tensor& X,
                                  int act, int epilogue, Tensor& Y) {
    constexpr const char* op = "linear_forward_batched_wq_ex";
    const int epi = epilogue & ~kLinearEpiFastAccum;  // accumulation is FP32 regardless
    if (Wq.dtype != Dtype::INT8 && Wq.dtype != Dtype::FP8_E4M3 && Wq.dtype != Dtype::FP8_E5M2) {
        fail(op, "Wq must be INT8, FP8_E4M3 or FP8_E5M2");
    }
    QuantLinear q = quant_weight(Wq, &scales, op);
    need(op, is_float(X.dtype), "X must be FP16, BF16 or FP32");
    need(op, X.cols == q.k, "X.cols must equal Wq.cols");
    need(op, act >= LACT_NONE && act <= LACT_QUICK_GELU, "unknown activation");
    need(op, epi >= EPI_STORE && epi <= EPI_SWIGLU, "unknown epilogue");
    need(op, !glu(epi) || (act == 0 && q.rows % 2 == 0), "geglu/swiglu needs act 0 and even Wq.rows");
    if (bias && bias->size() > 0) {
        need(op, bias->dtype == X.dtype && bias->size() == q.rows, "bias must be (out, 1) in X's dtype");
        q.bias = bias->data;
    }
    const int B = X.rows, out = glu(epi) ? q.rows / 2 : q.rows;
    if (epi == EPI_ACCUM) {
        need(op, Y.rows == B && Y.cols == out && Y.dtype == X.dtype, "accumulate needs Y (B, out) in X's dtype");
    } else {
        Y.device = X.device;
        ensure(Y, B, out, X.dtype);
    }
    if (B == 0) return;
    if (X.dtype == Dtype::FP32) {
        // FP32 activations: the dense linear on an FP32 copy of the weight.
        Tensor Wf = Tensor::empty_on(Wq.device, q.rows, q.k, Dtype::FP32);
        dequantize_rows(Wq, scales, Dtype::FP32, Wf);
        gpu::linear_forward_batched_ex(Wf, bias, X, act, epilogue, nullptr, Y);
        return;
    }
    q.x = X.data;
    q.dt = X.dtype;
    q.b = B;
    q.ldx = q.k;
    q.y = Y.data;
    q.ldy = out;
    q.act = act;
    q.epi = epi;
    quant_linear(q);
}

// From this many rows of Idx the expert linear runs grouped (where the backend can).
constexpr int kGroupedMinRows = 16;

// The expert linear: the GEMV with one (row, slot) pair a grid row, its
// expert read from Idx on the device (so a captured step replays it).
void moe_linear(const Tensor& W, int experts, const Tensor& Idx, const Tensor& X, bool swiglu, Tensor& Y) {
    constexpr const char* op = "moe_linear";
    QuantLinear q = quant_weight(W, nullptr, op);
    need(op, !byte_fmt(q.fmt), "W must be Q8_0, Q4_K or Q6_K");
    need(op, X.dtype == Dtype::FP16 || X.dtype == Dtype::BF16, "X must be FP16 or BF16");
    need(op, addr(X.data) % 16 == 0 && q.k % 8 == 0, "X must be 16-byte aligned with K a multiple of 8");
    const int N = W.rows / experts;
    const long long pairs = static_cast<long long>(Idx.rows) * Idx.cols;
    const int out = swiglu ? N / 2 : N;
    Y.device = X.device;
    ensure(Y, static_cast<int>(pairs), out, X.dtype);
    if (pairs == 0) return;
    q.rows = N;
    // a prefill's rows share experts: one grouped GEMM reads each expert once
    if (Idx.rows >= kGroupedMinRows && moe_linear_grouped(q, experts, Idx, X, swiglu, Y)) return;
    q.epi = swiglu ? EPI_SWIGLU : EPI_STORE;
    GemvCfg c = gemv_cfg(q.dev, q.fmt, q.k, 1);
    if (swiglu && c.nr < 2u) c.nr = 2u;
    const std::uint32_t code = (static_cast<std::uint32_t>(q.fmt) & 0x0fu) | (1u << 4) | ((c.unr & 0x0fu) << 8) |
                               ((c.nr & 0x0fu) << 12) | ((static_cast<std::uint32_t>(q.epi) & 0x0fu) << 20);
    Launch l;
    l.op = op;
    l.dev = q.dev;
    l.key = {MirKind::GemvQ, code, X.dtype, Dtype::FP32, static_cast<std::uint8_t>(c.lpr), Dtype::FP32,
             static_cast<std::uint8_t>(1u | 8u)};
    l.subgroup = c.sg;
    const std::uint64_t groups = cdiv(static_cast<std::uint64_t>(N), 256u / c.lpr * c.nr);
    need(op, groups <= 65535u && pairs <= 65535, "too many expert rows or pairs for one dispatch");
    l.grid.x = static_cast<std::uint32_t>(groups);
    l.grid.y = static_cast<std::uint32_t>(pairs);
    l.bytes = static_cast<double>(pairs) * (static_cast<double>(N) * q.rowbytes + 2.0 * (q.k + out));
    l.flops = 2.0 * static_cast<double>(pairs) * N * q.k;
    const std::int32_t xdiv = X.rows == pairs ? 1 : Idx.cols;
    const void* none = nullptr;
    launch(l, {X.data, q.w, static_cast<const void*>(Y.data), none, none, N, q.k, X.cols, out,
               static_cast<std::int32_t>(q.rowbytes), Idx.data, xdiv});
}

}  // namespace

void fill_vtable_quant(detail::OpsVTable& v) {
    fill(v.moe_linear, &moe_linear);
    fill(v.dequant_q4k_to_fp16, &dequant_q4k_to_fp16);
    fill(v.dequant_q8_0_to_fp16, &dequant_q8_0_to_fp16);
    fill(v.dequant_q6k_to_fp16, &dequant_q6k_to_fp16);
    fill(v.dequant_gguf_to_fp16, &dequant_gguf_to_fp16);
    fill(v.linear_forward_batched_gguf_fp16, &linear_forward_batched_gguf_fp16);
    fill(v.linear_forward_q4k_fp16, &linear_forward_q4k_fp16);
    fill(v.linear_forward_q8_0_fp16, &linear_forward_q8_0_fp16);
    fill(v.linear_forward_q6k_fp16, &linear_forward_q6k_fp16);
    fill(v.linear_forward_batched_q4k_fp16, &linear_forward_batched_q4k_fp16);
    fill(v.linear_forward_batched_q8_0_fp16, &linear_forward_batched_q8_0_fp16);
    fill(v.linear_forward_batched_q6k_fp16, &linear_forward_batched_q6k_fp16);
    fill(v.linear_forward_batched_int8w_fp16, &linear_forward_batched_int8w_fp16);
    fill(v.quantize_rows, &quantize_rows);
    fill(v.dequantize_rows, &dequantize_rows);
    fill(v.linear_forward_batched_wq_ex, &linear_forward_batched_wq_ex);
    fill(v.matmul_int8w_fp16, &matmul_int8w_fp16);
    fill(v.conv2d_int8w_fp16_forward, &conv2d_int8w_fp16_forward);
    fill(v.conv3d_int8w_fp16_forward, &conv3d_int8w_fp16_forward);
}

}  // namespace brotensor::gpu
