#include "mir_fa_aux.h"

#include "mir_common.h"
#include "mir_math.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::kernels {

namespace {

brass::Function* build_split_combine(brass::Module& mod, Dtype dt) {
    const std::string name = std::string("mir_fa_split_combine_") + (dt == Dtype::FP16 ? "f16" : "bf16");
    std::vector<Type> params = {
        Type::ptr(), Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(params));
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // p: 0:part_o 1:part_ml 2:O | 3:Lq 4:D 5:heads 6:hd 7:splits
    Value* part_o = p[0];
    Value* part_ml = p[1];
    Value* O = p[2];
    Value* Lq = p[3];
    Value* D = p[4];
    Value* heads = p[5];
    Value* hd = p[6];
    Value* splits = p[7];

    Value* row = kb.ctaid_x();
    Value* head = kb.ctaid_y();
    Value* b = kb.ctaid_z();
    Value* bs_base = c.b.build_mul(b, splits);
    Value* head2 = c.b.build_shl(head, c.i32(1));
    Value* head_col = c.b.build_mul(head, hd);

    Value* m = kb.for_range_reduce(
        c.i32(0), splits, c.i32(1), c.f32(-1e30f),
        [&](Value* s, Value* cur) -> Value* {
            Value* pr = c.b.build_add(c.b.build_mul(c.b.build_add(bs_base, s), Lq), row);
            Value* idx = c.b.build_add(c.b.build_mul(c.b.build_mul(pr, heads), c.i32(2)), head2);
            Value* mv = kb.load_f32(ptr_at(c, part_ml, idx, 4));
            Value* lv = kb.load_f32(ptr_at(c, part_ml, c.b.build_add(idx, c.i32(1)), 4));
            return c.b.build_select(c.b.build_sgt(lv, c.f32(0.0f)), kb.fmax(cur, mv), cur);
        });
    Value* l = kb.for_range_reduce(
        c.i32(0), splits, c.i32(1), c.f32(0.0f),
        [&](Value* s, Value* cur) -> Value* {
            Value* pr = c.b.build_add(c.b.build_mul(c.b.build_add(bs_base, s), Lq), row);
            Value* idx = c.b.build_add(c.b.build_mul(c.b.build_mul(pr, heads), c.i32(2)), head2);
            Value* mv = kb.load_f32(ptr_at(c, part_ml, idx, 4));
            Value* lv = kb.load_f32(ptr_at(c, part_ml, c.b.build_add(idx, c.i32(1)), 4));
            Value* ok = c.b.build_sgt(lv, c.f32(0.0f));
            Value* term = c.b.build_mul(kb.ex2_approx(c.b.build_sub(mv, m)), lv);
            return c.b.build_add(cur, c.b.build_select(ok, term, c.f32(0.0f)));
        });
    Value* inv = c.b.build_select(
        c.b.build_sgt(l, c.f32(0.0f)), kb.div_approx(c.f32(1.0f), l), c.f32(0.0f));
    Value* o_base = c.b.build_add(c.b.build_mul(c.b.build_add(c.b.build_mul(b, Lq), row), D), head_col);

    kb.for_range(kb.tid_x(), hd, c.i32(128), [&](Value* col) {
        Value* acc = kb.for_range_reduce(
            c.i32(0), splits, c.i32(1), c.f32(0.0f),
            [&](Value* s, Value* cur) -> Value* {
                Value* pr = c.b.build_add(c.b.build_mul(c.b.build_add(bs_base, s), Lq), row);
                Value* ml_idx = c.b.build_add(c.b.build_mul(c.b.build_mul(pr, heads), c.i32(2)), head2);
                Value* mv = kb.load_f32(ptr_at(c, part_ml, ml_idx, 4));
                Value* lv = kb.load_f32(ptr_at(c, part_ml, c.b.build_add(ml_idx, c.i32(1)), 4));
                Value* ok = c.b.build_sgt(lv, c.f32(0.0f));
                Value* w = c.b.build_select(ok, kb.ex2_approx(c.b.build_sub(mv, m)), c.f32(0.0f));
                Value* pv = kb.load_f32(ptr_at(c, part_o, c.b.build_add(c.b.build_add(c.b.build_mul(pr, D), head_col), col), 4));
                return c.b.build_fma_f32(w, pv, cur);
            });
        store_elem_dt(c, dt, O, c.b.build_add(o_base, col), c.b.build_mul(acc, inv));
    });

    c.b.build_ret_void();
    return finalize_fn(fn);
}

brass::Function* build_gather(brass::Module& mod, Dtype dt) {
    const std::string name = std::string("mir_fa_gather_") + (dt == Dtype::FP16 ? "f16" : "bf16");
    std::vector<Type> params = {
        Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(params));
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // p: 0:X 1:Y | 2:ldX 3:col0 4:rows 5:hd 6:rows_pad 7:ldY
    Value* total = c.b.build_mul(p[6], p[7]);
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, total), [&] {
        Value* r = c.b.build_udiv(idx, p[7]);
        Value* d = c.b.build_umod(idx, p[7]);
        Value* ok = c.b.build_and(c.b.build_slt(r, p[4]), c.b.build_slt(d, p[5]));
        Value* x_idx = c.b.build_add(c.b.build_add(c.b.build_mul(r, p[2]), p[3]), d);
        Value* raw = kb.load_u16(c.b.build_select(ok, ptr_at(c, p[0], x_idx, 2), p[0]));
        kb.store_u16(ptr_at(c, p[1], idx, 2), c.b.build_select(ok, raw, c.i32(0)));
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

brass::Function* build_gather_T(brass::Module& mod, Dtype dt, bool dup) {
    const std::string name = std::string("mir_fa_gather_T_") + (dt == Dtype::FP16 ? "f16" : "bf16") +
                             (dup ? "_dup" : "");
    std::vector<Type> params = {
        Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(params));
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // p: 0:X 1:Y | 2:ldX 3:col0 4:rows 5:hd 6:rows_pad 7:hdp 8:ldY
    Value* total = c.b.build_mul(p[7], p[6]);
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, total), [&] {
        Value* d = c.b.build_udiv(idx, p[6]);
        Value* r = c.b.build_umod(idx, p[6]);
        Value* ok = c.b.build_and(c.b.build_slt(r, p[4]), c.b.build_slt(d, p[5]));
        Value* x_idx = c.b.build_add(c.b.build_add(c.b.build_mul(r, p[2]), p[3]), d);
        Value* raw = kb.load_u16(c.b.build_select(ok, ptr_at(c, p[0], x_idx, 2), p[0]));
        Value* v = c.b.build_select(ok, raw, c.i32(0));
        Value* y_idx = c.b.build_add(c.b.build_mul(d, p[8]), r);
        kb.store_u16(ptr_at(c, p[1], y_idx, 2), v);
        if (dup) {
            kb.store_u16(ptr_at(c, p[1], c.b.build_add(y_idx, p[6]), 2), v);
        }
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

brass::Function* build_scatter_head(brass::Module& mod, Dtype dt) {
    const std::string name = std::string("mir_fa_scatter_head_") + (dt == Dtype::FP16 ? "f16" : "bf16");
    std::vector<Type> params = {
        Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(params));
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // p: 0:Y 1:Out | 2:L 3:D 4:col0 5:hd 6:ldY
    Value* total = c.b.build_mul(p[2], p[5]);
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, total), [&] {
        Value* l = c.b.build_udiv(idx, p[5]);
        Value* d = c.b.build_umod(idx, p[5]);
        Value* y_idx = c.b.build_add(c.b.build_mul(l, p[6]), d);
        Value* o_idx = c.b.build_add(c.b.build_add(c.b.build_mul(l, p[3]), p[4]), d);
        kb.store_u16(ptr_at(c, p[1], o_idx, 2), kb.load_u16(ptr_at(c, p[0], y_idx, 2)));
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

brass::Function* build_softmax_rows_f32(brass::Module& mod, Dtype dt, bool has_mask) {
    const std::string name = std::string("mir_fa_softmax_rows_") +
                             (dt == Dtype::FP16 ? "f16" : "bf16") + (has_mask ? "_m" : "");
    std::vector<Type> params = {
        Type::ptr(), Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::f32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(params));
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // p: 0:S 1:P 2:mask | 3:Lk 4:ld | 5:scale
    Value* s8 = kb.shared_alloc_f32(8);
    Value* row_off = c.b.build_mul(kb.ctaid_x(), p[4]);
    Value* srow = ptr_at(c, p[0], row_off, 4);
    Value* prow = ptr_at(c, p[1], row_off, 2);
    Value* tid = kb.tid_x();

    auto key_ok = [&](Value* k) -> Value* {
        if (!has_mask) return c.kb.const_i32(1);
        return c.b.build_sgt(kb.load_f32(ptr_at(c, p[2], k, 4)), c.f32(0.5f));
    };

    Value* local_max = kb.for_range_reduce(
        tid, p[3], c.i32(256), c.f32(-1e30f),
        [&](Value* k, Value* cur) -> Value* {
            Value* sv = c.b.build_mul(kb.load_f32(ptr_at(c, srow, k, 4)), p[5]);
            return has_mask ? c.b.build_select(key_ok(k), kb.fmax(cur, sv), cur) : kb.fmax(cur, sv);
        });
    Value* mx = emit_block_max_f32(c, s8, local_max);
    Value* empty = c.b.build_sle(mx, c.f32(-1e29f));

    Value* local_sum = kb.for_range_reduce(
        tid, p[3], c.i32(256), c.f32(0.0f),
        [&](Value* k, Value* cur) -> Value* {
            Value* ev = emit_exp(c, c.b.build_sub(c.b.build_mul(kb.load_f32(ptr_at(c, srow, k, 4)), p[5]), mx));
            Value* ok = has_mask ? key_ok(k) : c.i32(1);
            return c.b.build_add(cur, c.b.build_select(c.b.build_ne(ok, c.i32(0)), ev, c.f32(0.0f)));
        });
    Value* sum = emit_block_sum_f32(c, s8, local_sum);
    Value* valid_row = c.b.build_and(c.b.build_not(empty), c.b.build_sgt(sum, c.f32(0.0f)));
    Value* inv = c.b.build_select(valid_row, emit_div_rn(c, c.f32(1.0f), sum), c.f32(0.0f));

    kb.for_range(tid, p[4], c.i32(256), [&](Value* k) {
        Value* in_k = c.b.build_slt(k, p[3]);
        Value* safe_k = c.b.build_select(in_k, k, c.i32(0));
        Value* ev = emit_exp(c, c.b.build_sub(c.b.build_mul(kb.load_f32(ptr_at(c, srow, safe_k, 4)), p[5]), mx));
        Value* ok = has_mask ? c.b.build_and(in_k, c.b.build_sgt(kb.load_f32(ptr_at(c, p[2], safe_k, 4)), c.f32(0.5f)))
                             : in_k;
        Value* val = c.b.build_select(ok, c.b.build_mul(ev, inv), c.f32(0.0f));
        store_elem_dt(c, dt, prow, k, val);
    });

    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace

brass::Function* build_fa_aux_mir(brass::Module& mod, std::uint32_t op, Dtype dt, std::uint8_t flags) {
    switch (op) {
        case 0u: return build_split_combine(mod, dt);
        case 1u: return build_gather(mod, dt);
        case 2u: return build_gather_T(mod, dt, (flags & 1u) != 0);
        case 3u: return build_scatter_head(mod, dt);
        case 4u: return build_softmax_rows_f32(mod, dt, (flags & 1u) != 0);
        default: throw std::runtime_error("build_fa_aux_mir: unsupported op");
    }
}

}  // namespace brotensor::kernels
