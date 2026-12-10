#include "mir_moe.h"

#include "mir_math.h"
#include "op_codes.h"

#include <string>
#include <vector>

namespace brotensor::kernels {

namespace {

// Y[rg, :] = X[rg, :] * rsqrt(mean(X[rg, :]^2) + eps) * gamma[(rg % G) * D + :].
// Params: x (dt0), gamma (FP32), y (dt1) | RG, G, D | eps.
void build_hnorm(Ctx& c, const std::vector<Value*>& p, Dtype dx, Dtype dy) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_red = kb.shared_alloc_f32(8);
    Value* D = p[5];
    kb.for_range(kb.ctaid_x(), p[3], kb.nctaid_x(), [&](Value* rg) {
        Value* base = c.b.build_mul(rg, D);
        Value* gbase = c.b.build_mul(c.b.build_umod(rg, p[4]), D);
        Value* ss = kb.for_range_reduce(tid, D, block, c.f32(0.0f), [&](Value* j, Value* cur) {
            Value* x = load_elem_dt(c, dx, p[0], c.b.build_add(base, j));
            return c.b.build_fma_f32(x, x, cur);
        });
        Value* tot = emit_block_sum_f32(c, s_red, ss);
        Value* rstd = emit_rsqrt(c, c.b.build_add(c.b.build_mul(tot, c.b.build_sdiv(c.f32(1.0f), kb.u32_to_f32(D))), p[6]));
        kb.for_range(tid, D, block, [&](Value* j) {
            Value* i = c.b.build_add(base, j);
            Value* g = kb.load_f32(ptr_at(c, p[1], c.b.build_add(gbase, j), 4));
            store_elem_dt(c, dy, p[2], i, c.b.build_mul(c.b.build_mul(load_elem_dt(c, dx, p[0], i), rstd), g));
        });
    });
}

// Y[r, d] = mean over s of sigmoid(U[r, s, d]) * Hn[r, s, d].
// Params: u, hn (dt0), y (dt1) | R, S, D.
void build_hmix(Ctx& c, const std::vector<Value*>& p, Dtype dx, Dtype dy) {
    Value* S = p[4];
    Value* D = p[5];
    Value* inv_s = c.b.build_sdiv(c.f32(1.0f), c.kb.u32_to_f32(S));
    emit_vec_grid_stride(c, c.b.build_mul(p[3], D), 1, kMoeBlock, [&](Value* i) {
        Value* r = c.b.build_udiv(i, D);
        Value* d = c.b.build_sub(i, c.b.build_mul(r, D));
        Value* base = c.b.build_add(c.b.build_mul(c.b.build_mul(r, S), D), d);
        Value* acc = c.kb.for_range_reduce(c.i32(0), S, c.i32(1), c.f32(0.0f), [&](Value* s, Value* cur) {
            Value* at = c.b.build_add(base, c.b.build_mul(s, D));
            Value* u = load_elem_dt(c, dx, p[0], at);
            return c.b.build_fma_f32(emit_sigmoid(c, u), load_elem_dt(c, dx, p[1], at), cur);
        });
        store_elem_dt(c, dy, p[2], i, c.b.build_mul(acc, inv_s));
    });
}

// H[r, s, d] += 2 * sigmoid(W[r * ldw + s]) * O[r, d].
// Params: h (dt0), o (dt1), w (dt2) | R, S, D, ldw.
void build_hinject(Ctx& c, const std::vector<Value*>& p, Dtype dh, Dtype dob, Dtype dw) {
    Value* S = p[4];
    Value* D = p[5];
    Value* SD = c.b.build_mul(S, D);
    emit_vec_grid_stride(c, c.b.build_mul(p[3], SD), 1, kMoeBlock, [&](Value* i) {
        Value* r = c.b.build_udiv(i, SD);
        Value* rem = c.b.build_sub(i, c.b.build_mul(r, SD));
        Value* s = c.b.build_udiv(rem, D);
        Value* d = c.b.build_sub(rem, c.b.build_mul(s, D));
        Value* w = load_elem_dt(c, dw, p[2], c.b.build_add(c.b.build_mul(r, p[6]), s));
        Value* o = load_elem_dt(c, dob, p[1], c.b.build_add(c.b.build_mul(r, D), d));
        Value* a = c.b.build_mul(c.f32(2.0f), emit_sigmoid(c, w));
        store_elem_dt(c, dh, p[0], i, c.b.build_fma_f32(a, o, load_elem_dt(c, dh, p[0], i)));
    });
}

// Per (r, s): g = <K, Q> * scale; g = sign(g) sqrt(max(|g|, 1e-6));
// Y[r, s, :] = sigmoid(g) * V[r, :].
// Params: k, q (dt0), v, y (dt1) | RS, S, D | scale.
void build_ple_gate(Ctx& c, const std::vector<Value*>& p, Dtype dk, Dtype dv) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_red = kb.shared_alloc_f32(8);
    Value* D = p[6];
    kb.for_range(kb.ctaid_x(), p[4], kb.nctaid_x(), [&](Value* rs) {
        Value* base = c.b.build_mul(rs, D);
        Value* vbase = c.b.build_mul(c.b.build_udiv(rs, p[5]), D);
        Value* part = kb.for_range_reduce(tid, D, block, c.f32(0.0f), [&](Value* j, Value* cur) {
            Value* i = c.b.build_add(base, j);
            return c.b.build_fma_f32(load_elem_dt(c, dk, p[0], i), load_elem_dt(c, dk, p[1], i), cur);
        });
        Value* g = c.b.build_mul(emit_block_sum_f32(c, s_red, part), p[7]);
        Value* m = emit_sqrt(c, kb.fmax(kb.fabs(g), c.f32(1e-6f)));
        Value* gs = c.b.build_select(c.b.build_sgt(g, c.f32(0.0f)), m,
                                     c.b.build_select(c.b.build_slt(g, c.f32(0.0f)), c.b.build_neg(m), c.f32(0.0f)));
        Value* a = emit_sigmoid(c, gs);
        kb.for_range(tid, D, block, [&](Value* j) {
            Value* v = load_elem_dt(c, dv, p[2], c.b.build_add(vbase, j));
            store_elem_dt(c, dv, p[3], c.b.build_add(base, j), c.b.build_mul(a, v));
        });
    });
}

// Top-k of each row's first E logits, one workgroup per row: k rounds of a
// block argmax that skips the experts already chosen.
// Params: logits (FP32), idx (INT32), wt (FP32) | R, C, E, K, mode
// (bit 0: renormalize over the chosen; bit 1: column E is a shared expert's gate).
void build_route(Ctx& c, const std::vector<Value*>& p) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_red = kb.shared_alloc_f32(8);
    Value* s_v8 = kb.shared_alloc_f32(8);
    Value* s_i8 = kb.shared_alloc_i32(8);
    Value* s_sel = kb.shared_alloc_i32(16);
    Value* s_selv = kb.shared_alloc_f32(16);
    Value* C = p[4];
    Value* E = p[5];
    Value* K = p[6];
    Value* normalize = c.b.build_and(p[7], c.i32(1));
    Value* shared = c.b.build_lshr(c.b.build_and(p[7], c.i32(2)), c.i32(1));
    Value* KO = c.b.build_add(K, shared);
    kb.for_range(kb.ctaid_x(), p[3], kb.nctaid_x(), [&](Value* r) {
        Value* base = c.b.build_mul(r, C);
        kb.for_range(c.i32(0), K, c.i32(1), [&](Value* j) {
            auto best = kb.for_range_reduce_n(
                tid, E, block, {c.f32(-3.4028234663852886e38f), E}, [&](Value* col, const std::vector<Value*>& cur) {
                    Value* taken = kb.for_range_reduce(c.i32(0), j, c.i32(1), c.i32(0), [&](Value* t, Value* acc) {
                        Value* hit = c.b.build_eq(kb.shared_load_i32_indexed(s_sel, t), col);
                        return c.b.build_or(acc, c.b.build_select(hit, c.i32(1), c.i32(0)));
                    });
                    Value* v = kb.load_f32(ptr_at(c, p[0], c.b.build_add(base, col), 4));
                    Value* take = c.b.build_and(c.b.build_eq(taken, c.i32(0)), c.b.build_sgt(v, cur[0]));
                    return std::vector<Value*>{c.b.build_select(take, v, cur[0]), c.b.build_select(take, col, cur[1])};
                });
            Value* bi = emit_block_argmax_f32(c, s_v8, s_i8, best[0], best[1]);
            kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
                kb.shared_store_i32_indexed(s_sel, j, bi);
                kb.shared_store_f32_indexed(s_selv, j, kb.load_f32(ptr_at(c, p[0], c.b.build_add(base, bi), 4)));
            });
            kb.sync();
        });
        Value* m = kb.shared_load_f32_indexed(s_selv, c.i32(0));
        Value* part = kb.for_range_reduce(tid, E, block, c.f32(0.0f), [&](Value* col, Value* cur) {
            Value* v = kb.load_f32(ptr_at(c, p[0], c.b.build_add(base, col), 4));
            return c.b.build_add(cur, emit_exp(c, c.b.build_sub(v, m)));
        });
        Value* all = emit_block_sum_f32(c, s_red, part);
        kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
            Value* sel = kb.for_range_reduce(c.i32(0), K, c.i32(1), c.f32(0.0f), [&](Value* t, Value* acc) {
                return c.b.build_add(acc, emit_exp(c, c.b.build_sub(kb.shared_load_f32_indexed(s_selv, t), m)));
            });
            Value* inv = c.b.build_sdiv(c.f32(1.0f), c.b.build_select(c.b.build_eq(normalize, c.i32(1)), sel, all));
            Value* obase = c.b.build_mul(r, KO);
            kb.for_range(c.i32(0), K, c.i32(1), [&](Value* t) {
                Value* o = c.b.build_add(obase, t);
                kb.store_i32(ptr_at(c, p[1], o, 4), kb.shared_load_i32_indexed(s_sel, t));
                Value* w = emit_exp(c, c.b.build_sub(kb.shared_load_f32_indexed(s_selv, t), m));
                kb.store_f32(ptr_at(c, p[2], o, 4), c.b.build_mul(w, inv));
            });
            kb.if_then(c.b.build_eq(shared, c.i32(1)), [&] {
                Value* o = c.b.build_add(obase, K);
                kb.store_i32(ptr_at(c, p[1], o, 4), E);
                Value* g = kb.load_f32(ptr_at(c, p[0], c.b.build_add(base, E), 4));
                kb.store_f32(ptr_at(c, p[2], o, 4), emit_sigmoid(c, g));
            });
        });
        kb.sync();
    });
}

// Out[r, d] (+)= sum over s of Wt[r, s] * Y[r * S + s, d].
// Params: y (dt0), wt (FP32), out (dt0) | R, S, D, accumulate.
void build_combine(Ctx& c, const std::vector<Value*>& p, Dtype dt) {
    Value* S = p[4];
    Value* D = p[5];
    emit_vec_grid_stride(c, c.b.build_mul(p[3], D), 1, kMoeBlock, [&](Value* i) {
        Value* r = c.b.build_udiv(i, D);
        Value* d = c.b.build_sub(i, c.b.build_mul(r, D));
        Value* rs = c.b.build_mul(r, S);
        Value* acc = c.kb.for_range_reduce(c.i32(0), S, c.i32(1), c.f32(0.0f), [&](Value* s, Value* cur) {
            Value* row = c.b.build_add(rs, s);
            Value* w = c.kb.load_f32(ptr_at(c, p[1], row, 4));
            return c.b.build_fma_f32(w, load_elem_dt(c, dt, p[0], c.b.build_add(c.b.build_mul(row, D), d)), cur);
        });
        Value* prev = emit_if_else_values(
            c, c.b.build_eq(p[6], c.i32(1)), {Type::f32()},
            [&]() -> std::vector<Value*> { return {load_elem_dt(c, dt, p[2], i)}; },
            [&]() -> std::vector<Value*> { return {c.f32(0.0f)}; })[0];
        store_elem_dt(c, dt, p[2], i, c.b.build_add(acc, prev));
    });
}

}  // namespace

brass::Function* build_moe_mir(brass::Module& mod, std::uint32_t op, Dtype dt0, Dtype dt1, Dtype dt2) {
    std::vector<Type> params;
    switch (op) {
        case MOE_HNORM:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::f32()};
            break;
        case MOE_HMIX:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()};
            break;
        case MOE_HINJECT:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32()};
            break;
        case MOE_PLE_GATE:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(),
                      Type::f32()};
            break;
        case MOE_ROUTE:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
                      Type::i32()};
            break;
        case MOE_COMBINE:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32()};
            break;
        case MOE_QSA_SELECT:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32(),
                      Type::i32()};
            break;
        case MOE_ATTN_INDEXED:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(),
                      Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::i32(), Type::f32()};
            break;
        case MOE_QUANT_Q4K:
        case MOE_QUANT_Q8_0:
            params = {Type::ptr(), Type::ptr(), Type::i32()};
            break;
        case MOE_PLAN_COUNT:
            params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32()};
            break;
        case MOE_PLAN_SCAN:
            params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32()};
            break;
        case MOE_PLAN_PLACE:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()};
            break;
        case MOE_UNSORT:
            params = {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32()};
            break;
        default:
            return nullptr;
    }
    const std::string name = "mir_moe_" + std::to_string(op) + "_" + std::to_string(static_cast<int>(dt0)) + "_" +
                             std::to_string(static_cast<int>(dt1)) + "_" + std::to_string(static_cast<int>(dt2));
    Function* fn = mod.create_function(name, Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    switch (op) {
        case MOE_HNORM: build_hnorm(c, p, dt0, dt1); break;
        case MOE_HMIX: build_hmix(c, p, dt0, dt1); break;
        case MOE_HINJECT: build_hinject(c, p, dt0, dt1, dt2); break;
        case MOE_PLE_GATE: build_ple_gate(c, p, dt0, dt1); break;
        case MOE_ROUTE: build_route(c, p); break;
        case MOE_COMBINE: build_combine(c, p, dt0); break;
        case MOE_QSA_SELECT: build_qsa_select(c, p); break;
        case MOE_ATTN_INDEXED: build_attn_indexed(c, p, dt0, dt1 == Dtype::FP16); break;
        case MOE_QUANT_Q4K: build_quant_q4k(c, p, dt0); break;
        case MOE_QUANT_Q8_0: build_quant_q8_0(c, p, dt0); break;
        case MOE_PLAN_COUNT: build_moe_plan_count(c, p, dt0); break;
        case MOE_PLAN_SCAN: build_moe_plan_scan(c, p, dt0); break;
        case MOE_PLAN_PLACE: build_moe_plan_place(c, p, dt0); break;
        case MOE_UNSORT: build_moe_unsort(c, p, dt0); break;
        default: break;
    }
    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace brotensor::kernels
