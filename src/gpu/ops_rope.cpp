// Rotary position embedding on every GPU backend: rope_forward / rope_backward
// (angles from theta_base), rope_apply / rope_apply_backward (row tables),
// rope_apply_perhead, rope_qkv_packed_inplace (Q and K of a fused QKV row,
// tables indexed by a per-row position) and rope_apply_mrope (Qwen-VL's three
// position streams). One kernel (MirKind::Rope), interleaved-pair
// convention, FP32 / FP16 / BF16 storage with FP32 math, FP32 tables; the
// output is resized to X's shape and dtype.

#include "common.h"
#include "ops.h"

#include <cmath>

namespace brotensor::gpu {

using kernels::MirKind;

namespace {

struct RopeArgs {
    const void *x = nullptr, *ct = nullptr, *st = nullptr, *ch = nullptr, *sh = nullptr, *cw = nullptr,
               *sw = nullptr, *pt = nullptr, *ph = nullptr, *pw = nullptr;
    void* y = nullptr;
    std::uint32_t dt = 0, dh = 0, dw = 0;
    std::int32_t offset = 0;
    float ln_base = 0.0f;
};

void check_heads(const Tensor& X, int head_dim, int num_heads, const char* op, int sections = 1) {
    require_fp(X.dtype, op);
    if (head_dim <= 0 || (head_dim & 1) != 0) fail(op, "head_dim must be a positive even integer");
    if (num_heads <= 0) fail(op, "num_heads must be positive");
    if (X.cols != sections * num_heads * head_dim) {
        fail(op, sections == 1 ? "X.cols != num_heads * head_dim" : "QKV.cols != 3 * num_heads * head_dim");
    }
}

void check_table(const Tensor& t, long long n, const char* op) {
    if (t.dtype != Dtype::FP32) fail(op, "cos / sin tables must be FP32");
    if (t.size() != n) fail(op, "cos / sin tables must have " + std::to_string(n) + " elements");
}

void run(const char* op, const Tensor& X, std::uint32_t mode, bool bwd, const RopeArgs& a, int head_dim,
         int num_heads) {
    const long long total = static_cast<long long>(X.rows) * num_heads * (head_dim / 2);
    if (total == 0) return;
    if (total > 0x7fffffffLL) fail(op, "tensor too large");
    Launch l = launch_1d(op, X.device,
                         {MirKind::Rope, mode, X.dtype, X.dtype, 1, Dtype::FP32, static_cast<std::uint8_t>(bwd ? 1u : 0u)},
                         kernels::groups_1d(static_cast<std::uint32_t>(total), 1),
                         4.0 * static_cast<double>(total) * dtype_size_bytes(X.dtype));
    launch(l, {a.x, a.y, a.ct, a.st, a.ch, a.sh, a.cw, a.sw, a.pt, a.ph, a.pw, static_cast<std::uint32_t>(X.rows),
               static_cast<std::uint32_t>(num_heads), static_cast<std::uint32_t>(head_dim), a.dt, a.dh, a.dw,
               a.offset, a.ln_base});
}

void rope_theta(const char* op, const Tensor& X, int head_dim, int num_heads, int seq_offset, float theta_base,
                Tensor& Y, bool bwd) {
    check_heads(X, head_dim, num_heads, op);
    ensure(Y, X.rows, X.cols, X.dtype);
    RopeArgs a;
    a.x = X.data;
    a.y = Y.data;
    a.offset = seq_offset;
    a.ln_base = std::log(theta_base);  // logf, as the CPU reference computes it
    run(op, X, ROPE_THETA, bwd, a, head_dim, num_heads);
}

void rope_table(const char* op, const Tensor& X, const Tensor& cos_tbl, const Tensor& sin_tbl, int head_dim,
                int num_heads, Tensor& Y, std::uint32_t mode, bool bwd) {
    check_heads(X, head_dim, num_heads, op);
    const long long rows = mode == ROPE_PERHEAD ? static_cast<long long>(X.rows) * num_heads : X.rows;
    check_table(cos_tbl, rows * (head_dim / 2), op);
    check_table(sin_tbl, rows * (head_dim / 2), op);
    ensure(Y, X.rows, X.cols, X.dtype);
    RopeArgs a;
    a.x = X.data;
    a.y = Y.data;
    a.ct = cos_tbl.data;
    a.st = sin_tbl.data;
    run(op, X, mode, bwd, a, head_dim, num_heads);
}

void rope_forward(const Tensor& X, int head_dim, int num_heads, int seq_offset, float theta_base, Tensor& Y) {
    rope_theta("rope_forward", X, head_dim, num_heads, seq_offset, theta_base, Y, false);
}

void rope_backward(const Tensor& dY, int head_dim, int num_heads, int seq_offset, float theta_base, Tensor& dX) {
    rope_theta("rope_backward", dY, head_dim, num_heads, seq_offset, theta_base, dX, true);
}

void rope_apply(const Tensor& X, const Tensor& cos_tbl, const Tensor& sin_tbl, int head_dim, int num_heads,
                Tensor& Y) {
    rope_table("rope_apply", X, cos_tbl, sin_tbl, head_dim, num_heads, Y, ROPE_TABLE, false);
}

void rope_apply_backward(const Tensor& dY, const Tensor& cos_tbl, const Tensor& sin_tbl, int head_dim,
                         int num_heads, Tensor& dX) {
    rope_table("rope_apply_backward", dY, cos_tbl, sin_tbl, head_dim, num_heads, dX, ROPE_TABLE, true);
}

void rope_apply_perhead(const Tensor& X, const Tensor& cos_tbl, const Tensor& sin_tbl, int head_dim,
                        int num_heads, Tensor& Y) {
    rope_table("rope_apply_perhead", X, cos_tbl, sin_tbl, head_dim, num_heads, Y, ROPE_PERHEAD, false);
}

void rope_qkv_packed_inplace(Tensor& QKV, const Tensor& cos_tbl, const Tensor& sin_tbl, const Tensor& pos,
                             int num_heads, int head_dim) {
    constexpr const char* op = "rope_qkv_packed_inplace";
    check_heads(QKV, head_dim, num_heads, op, 3);
    const int half = head_dim / 2;
    if (cos_tbl.dtype != Dtype::FP32 || sin_tbl.dtype != Dtype::FP32) fail(op, "cos_tbl / sin_tbl must be FP32");
    if (cos_tbl.cols != half || sin_tbl.cols != half || sin_tbl.rows != cos_tbl.rows) {
        fail(op, "cos_tbl / sin_tbl must be (P, head_dim/2)");
    }
    if (pos.dtype != Dtype::INT32 || pos.size() != QKV.rows) fail(op, "pos must be (L, 1) INT32");
    RopeArgs a;
    a.x = QKV.data;
    a.ct = cos_tbl.data;
    a.st = sin_tbl.data;
    a.pt = pos.data;
    a.dh = static_cast<std::uint32_t>(cos_tbl.rows);  // positions >= P leave the row untouched
    run(op, QKV, ROPE_PACKED, false, a, head_dim, num_heads);
}

void rope_apply_mrope(const Tensor& X, const Tensor& cos_t, const Tensor& sin_t, const Tensor& cos_h,
                      const Tensor& sin_h, const Tensor& cos_w, const Tensor& sin_w, const int32_t* pos_t,
                      const int32_t* pos_h, const int32_t* pos_w, int head_dim, int num_heads, int d_t, int d_h,
                      int d_w, Tensor& Y) {
    constexpr const char* op = "rope_apply_mrope";
    check_heads(X, head_dim, num_heads, op);
    if (d_t < 0 || d_h < 0 || d_w < 0 || 2 * (d_t + d_h + d_w) != head_dim) fail(op, "2*(d_t + d_h + d_w) != head_dim");
    auto tables = [&](const Tensor& c, const Tensor& s, int da, const int32_t* p, const char* axis) {
        if (da == 0) return;
        if (c.dtype != Dtype::FP32 || s.dtype != Dtype::FP32) {
            fail(op, std::string("cos_") + axis + " / sin_" + axis + " must be FP32");
        }
        if (c.cols != da || s.cols != da) {
            fail(op, std::string("cos_") + axis + " / sin_" + axis + " must have d_" + axis + " columns");
        }
        if (!p) fail(op, std::string("pos_") + axis + " is null");
    };
    tables(cos_t, sin_t, d_t, pos_t, "t");
    tables(cos_h, sin_h, d_h, pos_h, "h");
    tables(cos_w, sin_w, d_w, pos_w, "w");
    ensure(Y, X.rows, X.cols, X.dtype);
    RopeArgs a;
    a.x = X.data;
    a.y = Y.data;
    if (d_t) { a.ct = cos_t.data; a.st = sin_t.data; }
    if (d_h) { a.ch = cos_h.data; a.sh = sin_h.data; }
    if (d_w) { a.cw = cos_w.data; a.sw = sin_w.data; }
    a.pt = pos_t;
    a.ph = pos_h;
    a.pw = pos_w;
    a.dt = static_cast<std::uint32_t>(d_t);
    a.dh = static_cast<std::uint32_t>(d_h);
    a.dw = static_cast<std::uint32_t>(d_w);
    run(op, X, ROPE_MROPE, false, a, head_dim, num_heads);
}

}  // namespace

void fill_vtable_rope(detail::OpsVTable& v) {
    fill(v.rope_forward, &rope_forward);
    fill(v.rope_backward, &rope_backward);
    fill(v.rope_apply, &rope_apply);
    fill(v.rope_apply_backward, &rope_apply_backward);
    fill(v.rope_apply_perhead, &rope_apply_perhead);
    fill(v.rope_qkv_packed_inplace, &rope_qkv_packed_inplace);
    fill(v.rope_apply_mrope, &rope_apply_mrope);
}

}  // namespace brotensor::gpu
