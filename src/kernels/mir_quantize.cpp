// Quantizers to the GGUF block formats on the device (ops/quant.h
// quantize_gguf): Q4_K as llama.cpp's quantize_row_q4_K_ref — per 32-element
// sub-block a weighted search for the scale and min whose 4-bit codes least-
// squares fit it, the sixteen packed to 6 bits under two FP16 super-block
// scales — and Q8_0 (one FP16 scale per 32 elements).
//
// Q4_K: a workgroup of kMoeBlock threads quantizes kMoeBlock / 8 super-blocks,
// one thread per sub-block. Q8_0: one thread per block.

#include "mir_moe.h"

#include "mir_math.h"

namespace brotensor::kernels {

namespace {

Value* f16_round(Ctx& c, Value* x) { return c.kb.f16_to_f32(c.kb.f32_to_f16(x)); }

Value* clampf(Ctx& c, Value* x, float lo, float hi) { return c.kb.clamp_f32(x, c.f32(lo), c.f32(hi)); }

Value* fmin(Ctx& c, Value* a, Value* b) { return c.b.build_select(c.b.build_slt(a, b), a, b); }

}  // namespace

// Params: x (dt), y (bytes) | nblocks.
void build_quant_q4k(Ctx& c, const std::vector<Value*>& p, Dtype dt) {
    auto& kb = c.kb;
    constexpr int kPer = static_cast<int>(kMoeBlock / 8);
    Value* tid = kb.tid_x();
    Value* s_a = kb.shared_alloc_f32(kMoeBlock);
    Value* s_b = kb.shared_alloc_f32(kMoeBlock);
    Value* s_ls = kb.shared_alloc_i32(kMoeBlock);
    Value* s_lm = kb.shared_alloc_i32(kMoeBlock);
    Value* lb = c.b.build_udiv(tid, c.i32(8));      // block within the group
    Value* j = c.b.build_sub(tid, c.b.build_mul(lb, c.i32(8)));
    Value* g0 = c.b.build_mul(lb, c.i32(8));        // the block's first thread
    Value* ngroups = c.b.build_udiv(c.b.build_add(p[2], c.i32(kPer - 1)), c.i32(kPer));
    kb.for_range(kb.ctaid_x(), ngroups, kb.nctaid_x(), [&](Value* grp) {
        Value* b = c.b.build_add(c.b.build_mul(grp, c.i32(kPer)), lb);
        Value* valid = c.b.build_slt(b, p[2]);
        Value* bs = c.b.build_select(valid, b, c.i32(0));
        Value* xb = c.b.build_mul(bs, c.i32(256));
        Value* base = c.b.build_add(xb, c.b.build_mul(j, c.i32(32)));
        auto x_at = [&](Value* i) { return load_elem_dt(c, dt, p[0], c.b.build_add(base, i)); };
        auto range32 = [&](Value* init, const std::function<Value*(Value*, Value*)>& f) {
            return kb.for_range_reduce(c.i32(0), c.i32(32), c.i32(1), init, f);
        };

        // the super-block's RMS: the weights' floor
        Value* ss = range32(c.f32(0.0f), [&](Value* i, Value* cur) {
            Value* x = x_at(i);
            return c.b.build_fma_f32(x, x, cur);
        });
        kb.shared_store_f32_indexed(s_a, tid, ss);
        kb.sync();
        Value* tot = kb.for_range_reduce(c.i32(0), c.i32(8), c.i32(1), c.f32(0.0f), [&](Value* k, Value* cur) {
            return c.b.build_add(cur, kb.shared_load_f32_indexed(s_a, c.b.build_add(g0, k)));
        });
        Value* av = emit_sqrt(c, c.b.build_mul(tot, c.f32(1.0f / 256.0f)));
        auto w_at = [&](Value* x) { return c.b.build_add(av, kb.fabs(x)); };

        auto st = kb.for_range_reduce_n(c.i32(0), c.i32(32), c.i32(1),
                                        {c.f32(3.4e38f), c.f32(-3.4e38f), c.f32(0.0f), c.f32(0.0f)},
                                        [&](Value* i, const std::vector<Value*>& cur) {
            Value* x = x_at(i);
            Value* w = w_at(x);
            return std::vector<Value*>{fmin(c, cur[0], x), kb.fmax(cur[1], x), c.b.build_add(cur[2], w),
                                       c.b.build_fma_f32(w, x, cur[3])};
        });
        Value* mn0 = fmin(c, st[0], c.f32(0.0f));
        Value* mx = st[1];
        Value* sum_w = st[2];
        Value* sum_x = st[3];
        Value* flat = c.b.build_eq(mx, mn0);
        auto span = [&](Value* mn) {
            Value* s = c.b.build_sub(mx, mn);
            return c.b.build_select(c.b.build_sgt(s, c.f32(0.0f)), s, c.f32(1.0f));
        };
        auto code = [&](Value* x, Value* iscale, Value* mn) {
            return clampf(c, c.b.build_round_f32(c.b.build_mul(iscale, c.b.build_sub(x, mn))), 0.0f, 15.0f);
        };
        Value* is0 = c.b.build_sdiv(c.f32(15.0f), span(mn0));
        Value* sc0 = c.b.build_sdiv(c.f32(1.0f), is0);
        Value* best0 = range32(c.f32(0.0f), [&](Value* i, Value* cur) {
            Value* x = x_at(i);
            Value* d = c.b.build_sub(c.b.build_fma_f32(sc0, code(x, is0, mn0), mn0), x);
            return c.b.build_fma_f32(c.b.build_mul(w_at(x), d), d, cur);
        });
        // nstep 20 candidate scales; a better fit replaces scale and min
        auto fit = kb.for_range_reduce_n(c.i32(0), c.i32(21), c.i32(1), {best0, sc0, mn0},
                                         [&](Value* is, const std::vector<Value*>& cur) {
            Value* mn = cur[2];
            Value* iscale = c.b.build_sdiv(
                c.b.build_add(c.f32(14.0f), c.b.build_mul(c.f32(0.1f), c.b.build_sitofp_f32_i32(is))), span(mn));
            auto sums = kb.for_range_reduce_n(c.i32(0), c.i32(32), c.i32(1), {c.f32(0.0f), c.f32(0.0f), c.f32(0.0f)},
                                              [&](Value* i, const std::vector<Value*>& s) {
                Value* x = x_at(i);
                Value* w = w_at(x);
                Value* l = code(x, iscale, mn);
                Value* wl = c.b.build_mul(w, l);
                return std::vector<Value*>{c.b.build_add(s[0], wl), c.b.build_fma_f32(wl, l, s[1]),
                                           c.b.build_fma_f32(wl, x, s[2])};
            });
            Value* D = c.b.build_sub(c.b.build_mul(sum_w, sums[1]), c.b.build_mul(sums[0], sums[0]));
            Value* okD = c.b.build_sgt(D, c.f32(0.0f));
            Value* Ds = c.b.build_select(okD, D, c.f32(1.0f));
            Value* tsc = c.b.build_sdiv(c.b.build_sub(c.b.build_mul(sum_w, sums[2]), c.b.build_mul(sum_x, sums[0])), Ds);
            Value* tmn = c.b.build_sdiv(c.b.build_sub(c.b.build_mul(sums[1], sum_x), c.b.build_mul(sums[0], sums[2])), Ds);
            Value* pos = c.b.build_sgt(tmn, c.f32(0.0f));
            Value* l2 = c.b.build_select(c.b.build_sgt(sums[1], c.f32(0.0f)), sums[1], c.f32(1.0f));
            tsc = c.b.build_select(pos, c.b.build_sdiv(sums[2], l2), tsc);
            tmn = c.b.build_select(pos, c.f32(0.0f), tmn);
            Value* mad = range32(c.f32(0.0f), [&](Value* i, Value* cur2) {
                Value* x = x_at(i);
                Value* d = c.b.build_sub(c.b.build_fma_f32(tsc, code(x, iscale, mn), tmn), x);
                return c.b.build_fma_f32(c.b.build_mul(w_at(x), d), d, cur2);
            });
            Value* take = c.b.build_and(okD, c.b.build_slt(mad, cur[0]));
            return std::vector<Value*>{c.b.build_select(take, mad, cur[0]), c.b.build_select(take, tsc, cur[1]),
                                       c.b.build_select(take, tmn, cur[2])};
        });
        Value* scale = c.b.build_select(flat, c.f32(0.0f), fit[1]);
        Value* nmin = c.b.build_neg(c.b.build_select(flat, mn0, fit[2]));
        kb.sync();
        kb.shared_store_f32_indexed(s_a, tid, scale);
        kb.shared_store_f32_indexed(s_b, tid, nmin);
        kb.sync();

        // the super-block scales, each sub-block's 6-bit scale and min
        auto mx2 = kb.for_range_reduce_n(c.i32(0), c.i32(8), c.i32(1), {c.f32(0.0f), c.f32(0.0f)},
                                         [&](Value* k, const std::vector<Value*>& cur) {
            Value* t = c.b.build_add(g0, k);
            return std::vector<Value*>{kb.fmax(cur[0], kb.shared_load_f32_indexed(s_a, t)),
                                       kb.fmax(cur[1], kb.shared_load_f32_indexed(s_b, t))};
        });
        auto inv63 = [&](Value* m) {
            return c.b.build_select(c.b.build_sgt(m, c.f32(0.0f)), c.b.build_sdiv(c.f32(63.0f), m), c.f32(0.0f));
        };
        Value* ls = kb.f32_to_i32(fmin(c, c.f32(63.0f), c.b.build_round_f32(c.b.build_mul(inv63(mx2[0]), scale))));
        Value* lm = kb.f32_to_i32(fmin(c, c.f32(63.0f), c.b.build_round_f32(c.b.build_mul(inv63(mx2[1]), nmin))));
        kb.shared_store_i32_indexed(s_ls, tid, ls);
        kb.shared_store_i32_indexed(s_lm, tid, lm);
        Value* d = f16_round(c, c.b.build_mul(mx2[0], c.f32(1.0f / 63.0f)));
        Value* dmin = f16_round(c, c.b.build_mul(mx2[1], c.f32(1.0f / 63.0f)));
        Value* ob = c.b.build_mul(bs, c.i32(144));
        auto byte_at = [&](Value* off) { return ptr_at(c, p[1], c.b.build_add(ob, off), 1); };
        kb.if_then(c.b.build_and(valid, c.b.build_eq(j, c.i32(0))), [&] {
            store_elem_dt(c, Dtype::FP16, p[1], c.b.build_mul(bs, c.i32(72)), d);
            store_elem_dt(c, Dtype::FP16, p[1], c.b.build_add(c.b.build_mul(bs, c.i32(72)), c.i32(1)), dmin);
        });
        kb.sync();
        auto ls_of = [&](Value* k) { return kb.shared_load_i32_indexed(s_ls, c.b.build_add(g0, k)); };
        auto lm_of = [&](Value* k) { return kb.shared_load_i32_indexed(s_lm, c.b.build_add(g0, k)); };
        kb.if_then(c.b.build_and(valid, c.b.build_slt(j, c.i32(4))), [&] {
            Value* j4 = c.b.build_add(j, c.i32(4));
            Value* hs = c.b.build_shl(c.b.build_lshr(ls_of(j4), c.i32(4)), c.i32(6));
            Value* hm = c.b.build_shl(c.b.build_lshr(lm_of(j4), c.i32(4)), c.i32(6));
            kb.store_u8(byte_at(c.b.build_add(c.i32(4), j)), c.b.build_or(ls, hs));
            kb.store_u8(byte_at(c.b.build_add(c.i32(8), j)), c.b.build_or(lm, hm));
            Value* lo = c.b.build_or(c.b.build_and(ls_of(j4), c.i32(15)),
                                     c.b.build_shl(c.b.build_and(lm_of(j4), c.i32(15)), c.i32(4)));
            kb.store_u8(byte_at(c.b.build_add(c.i32(12), j)), lo);
        });
        // codes from the rounded scales: thread 2c packs sub-blocks 2c (low) and 2c + 1 (high)
        kb.if_then(c.b.build_and(valid, c.b.build_eq(c.b.build_and(j, c.i32(1)), c.i32(0))), [&] {
            auto q = [&](Value* k, Value* x) {
                Value* ds = c.b.build_mul(d, c.b.build_sitofp_f32_i32(ls_of(k)));
                Value* dm = c.b.build_mul(dmin, c.b.build_sitofp_f32_i32(lm_of(k)));
                Value* dsz = c.b.build_select(c.b.build_eq(ds, c.f32(0.0f)), c.f32(1.0f), ds);
                Value* l = clampf(c, c.b.build_round_f32(c.b.build_sdiv(c.b.build_add(x, dm), dsz)), 0.0f, 15.0f);
                return c.b.build_select(c.b.build_eq(ds, c.f32(0.0f)), c.i32(0), kb.f32_to_i32(l));
            };
            Value* j1 = c.b.build_add(j, c.i32(1));
            kb.for_range(c.i32(0), c.i32(32), c.i32(1), [&](Value* l) {
                Value* lo = q(j, x_at(l));
                Value* hi = q(j1, load_elem_dt(c, dt, p[0], c.b.build_add(c.b.build_add(base, c.i32(32)), l)));
                Value* off = c.b.build_add(c.i32(16), c.b.build_add(c.b.build_mul(j, c.i32(16)), l));
                kb.store_u8(byte_at(off), c.b.build_or(lo, c.b.build_shl(hi, c.i32(4))));
            });
        });
        kb.sync();
    });
}

// Params: x (dt), y (bytes) | nblocks.
void build_quant_q8_0(Ctx& c, const std::vector<Value*>& p, Dtype dt) {
    auto& kb = c.kb;
    emit_vec_grid_stride(c, p[2], 1, kMoeBlock, [&](Value* b) {
        Value* base = c.b.build_mul(b, c.i32(32));
        auto x_at = [&](Value* i) { return load_elem_dt(c, dt, p[0], c.b.build_add(base, i)); };
        Value* amax = kb.for_range_reduce(c.i32(0), c.i32(32), c.i32(1), c.f32(0.0f), [&](Value* i, Value* cur) {
            return kb.fmax(cur, kb.fabs(x_at(i)));
        });
        Value* d = c.b.build_mul(amax, c.f32(1.0f / 127.0f));
        Value* id = c.b.build_select(c.b.build_sgt(d, c.f32(0.0f)), c.b.build_sdiv(c.f32(1.0f), d), c.f32(0.0f));
        store_elem_dt(c, Dtype::FP16, p[1], c.b.build_mul(b, c.i32(17)), d);
        Value* ob = c.b.build_add(c.b.build_mul(b, c.i32(34)), c.i32(2));
        kb.for_range(c.i32(0), c.i32(32), c.i32(1), [&](Value* i) {
            Value* q = kb.f32_to_i32(c.b.build_round_f32(c.b.build_mul(x_at(i), id)));
            kb.store_u8(ptr_at(c, p[1], c.b.build_add(ob, i), 1), c.b.build_and(q, c.i32(255)));
        });
    });
}

}  // namespace brotensor::kernels
