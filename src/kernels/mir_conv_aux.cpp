#include "mir_conv_aux.h"

#include "mir_common.h"
#include "mir_math.h"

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
        case 5u: return build_resblock_shift(mod, dt, (flags & 1u) != 0);
        case 6u: return build_resblock_sum_hw(mod, dt);
        case 7u: return build_splitk_fold(mod, dt);
        default: throw std::runtime_error("build_conv_aux_mir: unknown op");
    }
}

}  // namespace brotensor::kernels
