#include "mir_lstm.h"

#include "mir_math.h"
#include "../vulkan/shaders/op_codes.h"

#include <string>

namespace brotensor::kernels {

static_assert(kLstmStepOp == LS_STEP);

brass::Function* build_lstm_mir(brass::Module& mod, std::uint32_t mode, bool has_bhh, bool has_c0) {
    const std::string name = "mir_lstm_" + std::to_string(mode) + "_b" + std::to_string(has_bhh ? 1 : 0) +
                             "_c" + std::to_string(has_c0 ? 1 : 0);
    auto* fn = mod.create_function(
        name, Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(),
         Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()});
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    Value *gates = p[0], *cell = p[1], *y = p[2], *bhh = p[3], *c0 = p[4];
    Value *dy = p[5], *dz = p[6], *dh_buf = p[7], *dc_buf = p[8];
    Value *B = p[9], *H = p[10], *row0 = p[11];

    Value* G = c.b.build_mul(H, c.i32(4));
    Value* total = c.b.build_mul(B, H);
    Value* row0_gt0 = c.b.build_ugt(row0, c.i32(0));

    c.kb.for_range(c.kb.global_tid_x(), total, grid_stride_ew(c), [&](Value* e) {
        Value* b = c.b.build_udiv(e, H);
        Value* n = c.b.build_umod(e, H);
        Value* row = c.b.build_add(row0, b);
        Value* gr = c.b.build_mul(row, G);
        Value* rn_idx = c.b.build_add(c.b.build_mul(row, H), n);
        Value* bn_idx = c.b.build_add(c.b.build_mul(b, H), n);

        Value* cprev = emit_if_else_values(
            c, row0_gt0, {Type::f32()},
            [&]() -> std::vector<Value*> {
                Value* prev_idx = c.b.build_add(c.b.build_mul(c.b.build_sub(row, B), H), n);
                return {c.kb.load_f32(ptr_at(c, cell, prev_idx, 4))};
            },
            [&]() -> std::vector<Value*> {
                return {has_c0 ? c.kb.load_f32(ptr_at(c, c0, bn_idx, 4)) : c.f32(0.0f)};
            })[0];

        Value* h2 = c.b.build_mul(H, c.i32(2));
        Value* h3 = c.b.build_mul(H, c.i32(3));
        Value* gi0 = c.b.build_add(gr, n);
        Value* gi1 = c.b.build_add(gi0, H);
        Value* gi2 = c.b.build_add(gi0, h2);
        Value* gi3 = c.b.build_add(gi0, h3);

        if (mode == LS_FWD) {
            Value* zi = c.kb.load_f32(ptr_at(c, gates, gi0, 4));
            Value* zf = c.kb.load_f32(ptr_at(c, gates, gi1, 4));
            Value* zg = c.kb.load_f32(ptr_at(c, gates, gi2, 4));
            Value* zo = c.kb.load_f32(ptr_at(c, gates, gi3, 4));
            if (has_bhh) {
                zi = c.b.build_add(zi, c.kb.load_f32(ptr_at(c, bhh, n, 4)));
                zf = c.b.build_add(zf, c.kb.load_f32(ptr_at(c, bhh, c.b.build_add(H, n), 4)));
                zg = c.b.build_add(zg, c.kb.load_f32(ptr_at(c, bhh, c.b.build_add(h2, n), 4)));
                zo = c.b.build_add(zo, c.kb.load_f32(ptr_at(c, bhh, c.b.build_add(h3, n), 4)));
            }
            Value* ig = emit_sigmoid(c, zi);
            Value* fg = emit_sigmoid(c, zf);
            Value* gg = emit_tanh(c, zg);
            Value* og = emit_sigmoid(c, zo);
            Value* cn = c.b.build_add(c.b.build_mul(fg, cprev), c.b.build_mul(ig, gg));
            c.kb.store_f32(ptr_at(c, gates, gi0, 4), ig);
            c.kb.store_f32(ptr_at(c, gates, gi1, 4), fg);
            c.kb.store_f32(ptr_at(c, gates, gi2, 4), gg);
            c.kb.store_f32(ptr_at(c, gates, gi3, 4), og);
            c.kb.store_f32(ptr_at(c, cell, rn_idx, 4), cn);
            c.kb.store_f32(ptr_at(c, y, rn_idx, 4), c.b.build_mul(og, emit_tanh(c, cn)));
        } else {
            Value* ig = c.kb.load_f32(ptr_at(c, gates, gi0, 4));
            Value* fg = c.kb.load_f32(ptr_at(c, gates, gi1, 4));
            Value* gg = c.kb.load_f32(ptr_at(c, gates, gi2, 4));
            Value* og = c.kb.load_f32(ptr_at(c, gates, gi3, 4));
            Value* tc = emit_tanh(c, c.kb.load_f32(ptr_at(c, cell, rn_idx, 4)));
            Value* dh = c.b.build_add(c.kb.load_f32(ptr_at(c, dy, rn_idx, 4)),
                                      c.kb.load_f32(ptr_at(c, dh_buf, bn_idx, 4)));
            Value* one_m_tc2 = c.b.build_sub(c.f32(1.0f), c.b.build_mul(tc, tc));
            Value* dc = c.b.build_add(c.b.build_mul(c.b.build_mul(dh, og), one_m_tc2),
                                      c.kb.load_f32(ptr_at(c, dc_buf, bn_idx, 4)));
            c.kb.store_f32(ptr_at(c, dz, gi0, 4),
                           c.b.build_mul(c.b.build_mul(dc, gg), c.b.build_mul(ig, c.b.build_sub(c.f32(1.0f), ig))));
            c.kb.store_f32(ptr_at(c, dz, gi1, 4),
                           c.b.build_mul(c.b.build_mul(dc, cprev), c.b.build_mul(fg, c.b.build_sub(c.f32(1.0f), fg))));
            c.kb.store_f32(ptr_at(c, dz, gi2, 4),
                           c.b.build_mul(c.b.build_mul(dc, ig), c.b.build_sub(c.f32(1.0f), c.b.build_mul(gg, gg))));
            c.kb.store_f32(ptr_at(c, dz, gi3, 4),
                           c.b.build_mul(c.b.build_mul(dh, tc), c.b.build_mul(og, c.b.build_sub(c.f32(1.0f), og))));
            c.kb.store_f32(ptr_at(c, dc_buf, bn_idx, 4), c.b.build_mul(dc, fg));
        }
    });

    c.b.build_ret_void();
    return finalize_fn(fn);
}

brass::Function* build_lstm_step_mir(brass::Module& mod, Dtype dt) {
    const std::string name = "mir_lstm_step_" + std::to_string(static_cast<int>(dt));
    auto* fn = mod.create_function(
        name, Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(),
         Type::i32(), Type::i32(), Type::i32(), Type::i32()});
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // gates_f(0) whh_f(1) gates_r(2) whh_r(3) y(4) cell(5) T(6) H(7) step(8) ldy(9)
    Value *y = p[4], *cell = p[5], *T = p[6], *H = p[7], *step = p[8], *ldy = p[9];
    constexpr std::uint32_t kWarps = kLstmStepBlock / 32u;

    Value* lane = c.b.build_and(c.kb.tid_x(), c.i32(31));
    Value* unit = c.b.build_add(c.b.build_mul(c.kb.ctaid_x(), c.i32(static_cast<int>(kWarps))),
                                c.b.build_lshr(c.kb.tid_x(), c.i32(5)));
    Value* dir = c.kb.ctaid_y();
    Value* has_prev = c.b.build_ugt(step, c.i32(0));
    Value* G = c.b.build_mul(H, c.i32(4));

    auto body = [&](Value* gates, Value* whh, bool reverse) {
        Value* t = reverse ? c.b.build_sub(c.b.build_sub(T, c.i32(1)), step) : step;
        Value* t_prev = reverse ? c.b.build_add(t, c.i32(1)) : c.b.build_sub(t, c.i32(1));
        Value* col0 = reverse ? H : c.i32(0);
        Value* hp_row = c.b.build_add(c.b.build_mul(t_prev, ldy), col0);

        // z_q = W_hh[q*H + unit, :] . h_{t-1}, lanes striding the row.
        std::vector<Value*> zero(4, c.f32(0.0f));
        std::vector<Value*> acc = emit_if_else_values(
            c, has_prev, std::vector<Type>(4, Type::f32()),
            [&]() -> std::vector<Value*> {
                return c.kb.for_range_reduce_n(
                    lane, H, c.i32(32), zero, [&](Value* k, const std::vector<Value*>& a) {
                        Value* hk = load_elem_dt(c, dt, y, c.b.build_add(hp_row, k));
                        std::vector<Value*> out(4);
                        for (int q = 0; q < 4; ++q) {
                            Value* row = c.b.build_add(c.b.build_mul(c.i32(q), H), unit);
                            Value* w = load_elem_dt(c, dt, whh, c.b.build_add(c.b.build_mul(row, H), k));
                            out[q] = c.b.build_fma_f32(w, hk, a[q]);
                        }
                        return out;
                    });
            },
            [&]() -> std::vector<Value*> { return zero; });
        for (int q = 0; q < 4; ++q) {
            for (std::uint32_t m = 16; m >= 1; m >>= 1) acc[q] = c.b.build_add(acc[q], c.kb.shfl_bfly_f32(acc[q], m));
        }

        c.kb.if_then(c.b.build_eq(lane, c.i32(0)), [&] {
            Value* g_row = c.b.build_add(c.b.build_mul(t, G), unit);
            Value* z[4];
            for (int q = 0; q < 4; ++q) {
                Value* gi = c.b.build_add(g_row, c.b.build_mul(c.i32(q), H));
                z[q] = c.b.build_add(acc[q], load_elem_dt(c, dt, gates, gi));
            }
            Value* ci = c.b.build_add(c.b.build_mul(dir, H), unit);
            Value* c_prev = c.b.build_select(has_prev, c.kb.load_f32(ptr_at(c, cell, ci, 4)), c.f32(0.0f));
            Value* cn = c.b.build_add(c.b.build_mul(emit_sigmoid(c, z[1]), c_prev),
                                      c.b.build_mul(emit_sigmoid(c, z[0]), emit_tanh(c, z[2])));
            c.kb.store_f32(ptr_at(c, cell, ci, 4), cn);
            Value* h = c.b.build_mul(emit_sigmoid(c, z[3]), emit_tanh(c, cn));
            store_elem_dt(c, dt, y, c.b.build_add(c.b.build_add(c.b.build_mul(t, ldy), col0), unit), h);
        });
    };

    c.kb.if_then(c.b.build_ult(unit, H), [&] {
        c.kb.if_then(c.b.build_eq(dir, c.i32(0)), [&] { body(p[0], p[1], false); });
        c.kb.if_then(c.b.build_ne(dir, c.i32(0)), [&] { body(p[2], p[3], true); });
    });

    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace brotensor::kernels
