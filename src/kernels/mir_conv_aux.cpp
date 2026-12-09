#include "mir_conv_aux.h"

#include "mir_common.h"
#include "mir_math.h"
#include "mir_quant_helpers.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::kernels {

namespace {

constexpr int kAuxBlock = 256;

// Accumulates `delta` into `base[idx]` for FP32, FP16, or BF16 using 64-bit addressing.
void accum_elem_dt_i64(Ctx& c, Dtype dt, Value* base, Value* idx64, Value* delta) {
    Value* p = c.b.build_add(base, c.b.build_shl(idx64, c.kb.const_i64(dt == Dtype::FP32 ? 2 : 1)));
    Value* prev = load_lanes(c, dt, 1, p)[0];
    store_lanes(c, dt, 1, p, {c.b.build_add(prev, delta)});
}

Value* block_sum_256(Ctx& c, Value* s_buf, Value* tid, Value* local_acc) {
    c.kb.shared_store_f32_indexed(s_buf, tid, local_acc);
    c.kb.sync();
    for (int s = 128; s > 0; s >>= 1) {
        c.kb.if_then(c.b.build_slt(tid, c.i32(s)), [&] {
            Value* v = c.b.build_add(
                c.kb.shared_load_f32_indexed(s_buf, tid),
                c.kb.shared_load_f32_indexed(s_buf, c.b.build_add(tid, c.i32(s))));
            c.kb.shared_store_f32_indexed(s_buf, tid, v);
        });
        c.kb.sync();
    }
    return c.kb.shared_load_f32_indexed(s_buf, c.i32(0));
}

Function* build_conv3d_int8w(Module& mod, bool has_bias) {
    std::vector<Type> params(5, Type::ptr());
    params.insert(params.end(), 24, Type::i32());
    // 0:X 1:W 2:scales 3:bias 4:Y
    // 5:N 6:Cin 7:Tin 8:H 9:Win 10:Cout 11:kT 12:kH 13:kW 14:To 15:Ho 16:Wo
    // 17:st 18:sh 19:sw 20:pt 21:ph 22:pw 23:dt 24:dh 25:dw 26:Cgi 27:Cgo 28:total
    Function* fn = mod.create_function("mir_conv3d_int8w_fp16", Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, p[28]), [&] {
        Value* ow = c.b.build_umod(idx, p[16]);
        Value* t0 = c.b.build_udiv(idx, p[16]);
        Value* oh = c.b.build_umod(t0, p[15]);
        Value* t1 = c.b.build_udiv(t0, p[15]);
        Value* ot = c.b.build_umod(t1, p[14]);
        Value* t2 = c.b.build_udiv(t1, p[14]);
        Value* oc = c.b.build_umod(t2, p[10]);
        Value* n = c.b.build_udiv(t2, p[10]);

        Value* it0 = c.b.build_sub(c.b.build_mul(ot, p[17]), p[20]);
        Value* ih0 = c.b.build_sub(c.b.build_mul(oh, p[18]), p[21]);
        Value* iw0 = c.b.build_sub(c.b.build_mul(ow, p[19]), p[22]);
        Value* scale = kb.load_f32(ptr_at(c, p[2], oc, 4));
        Value* ic_abs_base = c.b.build_mul(c.b.build_udiv(oc, p[27]), p[26]);
        Value* khw = c.b.build_mul(p[12], p[13]);
        Value* kthw = c.b.build_mul(p[11], khw);
        Value* w_oc_base = c.b.build_mul(oc, c.b.build_mul(p[26], kthw));
        Value* hwi = c.b.build_mul(p[8], p[9]);
        Value* thwi = c.b.build_mul(p[7], hwi);
        Value* x_n_base = c.b.build_mul(n, c.b.build_mul(p[6], thwi));

        Value* acc = kb.for_range_reduce(
            c.i32(0), p[26], c.i32(1), c.f32(0.0f),
            [&](Value* ic_loc, Value* a0) -> Value* {
                Value* ic = c.b.build_add(ic_abs_base, ic_loc);
                Value* w_ic = c.b.build_add(w_oc_base, c.b.build_mul(ic_loc, kthw));
                Value* x_ic = c.b.build_add(x_n_base, c.b.build_mul(ic, thwi));
                return kb.for_range_reduce(
                    c.i32(0), p[11], c.i32(1), a0,
                    [&](Value* kt, Value* a1) -> Value* {
                        Value* it = c.b.build_add(it0, c.b.build_mul(kt, p[23]));
                        Value* t_ok = c.b.build_and(c.b.build_sge(it, c.i32(0)), c.b.build_slt(it, p[7]));
                        return emit_if_else_values(
                            c, t_ok, {Type::f32()},
                            [&]() -> std::vector<Value*> {
                                Value* w_kt = c.b.build_add(w_ic, c.b.build_mul(kt, khw));
                                Value* x_t = c.b.build_add(x_ic, c.b.build_mul(it, hwi));
                                return {kb.for_range_reduce(
                                    c.i32(0), p[12], c.i32(1), a1,
                                    [&](Value* kh, Value* a2) -> Value* {
                                        Value* ih = c.b.build_add(ih0, c.b.build_mul(kh, p[24]));
                                        Value* h_ok = c.b.build_and(
                                            c.b.build_sge(ih, c.i32(0)), c.b.build_slt(ih, p[8]));
                                        return emit_if_else_values(
                                            c, h_ok, {Type::f32()},
                                            [&]() -> std::vector<Value*> {
                                                Value* w_kh = c.b.build_add(w_kt, c.b.build_mul(kh, p[13]));
                                                Value* x_h = c.b.build_add(x_t, c.b.build_mul(ih, p[9]));
                                                return {kb.for_range_reduce(
                                                    c.i32(0), p[13], c.i32(1), a2,
                                                    [&](Value* kw, Value* a3) -> Value* {
                                                        Value* iw = c.b.build_add(iw0, c.b.build_mul(kw, p[25]));
                                                        Value* w_ok = c.b.build_and(
                                                            c.b.build_sge(iw, c.i32(0)), c.b.build_slt(iw, p[9]));
                                                        return emit_if_else_values(
                                                            c, w_ok, {Type::f32()},
                                                            [&]() -> std::vector<Value*> {
                                                                Value* xv = load_elem_dt(
                                                                    c, Dtype::FP16, p[0], c.b.build_add(x_h, iw));
                                                                Value* ub = kb.load_u8(
                                                                    ptr_at(c, p[1], c.b.build_add(w_kh, kw), 1));
                                                                Value* wv = c.b.build_mul(
                                                                    emit_s8_byte_to_f32(c, ub), scale);
                                                                return {c.b.build_fma_f32(xv, wv, a3)};
                                                            },
                                                            [&]() -> std::vector<Value*> { return {a3}; })[0];
                                                    })};
                                            },
                                            [&]() -> std::vector<Value*> { return {a2}; })[0];
                                    })};
                            },
                            [&]() -> std::vector<Value*> { return {a1}; })[0];
                    });
            });
        if (has_bias) acc = c.b.build_add(acc, load_elem_dt(c, Dtype::FP16, p[3], oc));
        store_elem_dt(c, Dtype::FP16, p[4], idx, acc);
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

Function* build_resblock_shift(Module& mod, Dtype dt, bool has_N) {
    std::vector<Type> params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()};
    Function* fn = mod.create_function("mir_resblock_add_shift", Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // 0:Y 1:shift | 2:N 3:C 4:spatial
    Value* total = c.b.build_mul(p[2], c.b.build_mul(p[3], p[4]));
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, total), [&] {
        Value* t = c.b.build_udiv(idx, p[4]);
        Value* ch = c.b.build_umod(t, p[3]);
        Value* n = c.b.build_udiv(t, p[3]);
        Value* sidx = has_N ? c.b.build_add(c.b.build_mul(n, p[3]), ch) : ch;
        Value* yv = load_elem_dt(c, dt, p[0], idx);
        Value* sv = load_elem_dt(c, dt, p[1], sidx);
        store_elem_dt(c, dt, p[0], idx, c.b.build_add(yv, sv));
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

Function* build_resblock_sum_hw(Module& mod, Dtype dt) {
    std::vector<Type> params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()};
    Function* fn = mod.create_function("mir_resblock_sum_hw", Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // 0:dh2 1:d_shift | 2:N 3:C 4:spatial
    Value* s_buf = kb.shared_alloc_f32(kAuxBlock);
    Value* nc = kb.ctaid_x();
    Value* tid = kb.tid_x();
    kb.if_then(c.b.build_slt(nc, c.b.build_mul(p[2], p[3])), [&] {
        Value* rbase = c.b.build_mul(c.b.build_zext_i64(nc), c.b.build_zext_i64(p[4]));
        Value* row = c.b.build_add(p[0], c.b.build_shl(rbase, kb.const_i64(1)));
        Value* local = kb.for_range_reduce(
            tid, p[4], c.i32(kAuxBlock), c.f32(0.0f),
            [&](Value* i, Value* cur) -> Value* {
                return c.b.build_add(cur, load_elem_dt(c, dt, row, i));
            });
        Value* sum = block_sum_256(c, s_buf, tid, local);
        kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
            accum_elem_dt_i64(c, dt, p[1], c.b.build_zext_i64(nc), sum);
        });
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

Function* build_splitk_fold(Module& mod, Dtype dt) {
    std::vector<Type> params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32()};
    Function* fn = mod.create_function("mir_conv2d_splitk_fold", Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // 0:part(f32) 1:dst(dt) | 2:n 3:S
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, p[2]), [&] {
        Value* n64 = c.b.build_zext_i64(p[2]);
        Value* idx64 = c.b.build_zext_i64(idx);
        Value* acc = kb.for_range_reduce(
            c.i32(0), p[3], c.i32(1), c.f32(0.0f),
            [&](Value* s, Value* cur) -> Value* {
                Value* off = c.b.build_add(c.b.build_mul(c.b.build_zext_i64(s), n64), idx64);
                Value* v = kb.load_f32(c.b.build_add(p[0], c.b.build_shl(off, kb.const_i64(2))));
                return c.b.build_add(cur, v);
            });
        accum_elem_dt_i64(c, dt, p[1], idx64, acc);
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace

Function* build_conv_aux_mir(Module& mod, std::uint32_t op, Dtype dt, std::uint8_t flags) {
    switch (op) {
        case 3u: return build_conv3d_int8w(mod, (flags & 1u) != 0);
        case 5u: return build_resblock_shift(mod, dt, (flags & 1u) != 0);
        case 6u: return build_resblock_sum_hw(mod, dt);
        case 7u: return build_splitk_fold(mod, dt);
        default: throw std::runtime_error("build_conv_aux_mir: unknown op");
    }
}

}  // namespace brotensor::kernels
