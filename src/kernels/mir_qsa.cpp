// Query-selected sparse attention (ops/moe.h): the per-query top-k of
// complete token groups (MOE_QSA_SELECT) and attention over the cache rows
// a query lists (MOE_ATTN_INDEXED). One workgroup of kMoeBlock threads per
// row (select) or per (row, query head) (attention).

#include "mir_moe.h"

#include "mir_math.h"

#include <cstdint>
#include <utility>

namespace brotensor::kernels {

namespace {

constexpr float kNegMax = -3.4028234663852886e38f;

// Over the block's threads: {exclusive prefix of v, total}. s_buf holds kMoeBlock i32.
std::pair<Value*, Value*> block_scan_i32(Ctx& c, Value* s_buf, Value* v) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    kb.shared_store_i32_indexed(s_buf, tid, v);
    kb.sync();
    Value* acc = v;
    for (std::uint32_t off = 1; off < kMoeBlock; off <<= 1) {
        Value* has = c.b.build_sge(tid, c.i32(static_cast<int>(off)));
        Value* src = c.b.build_select(has, c.b.build_sub(tid, c.i32(static_cast<int>(off))), c.i32(0));
        Value* o = kb.shared_load_i32_indexed(s_buf, src);
        acc = c.b.build_add(acc, c.b.build_select(has, o, c.i32(0)));
        kb.sync();
        kb.shared_store_i32_indexed(s_buf, tid, acc);
        kb.sync();
    }
    Value* total = kb.shared_load_i32_indexed(s_buf, c.i32(static_cast<int>(kMoeBlock - 1)));
    kb.sync();
    return {c.b.build_sub(acc, v), total};
}

Value* select_i32(Ctx& c, Value* cond) { return c.b.build_select(cond, c.i32(1), c.i32(0)); }

}  // namespace

// Params: scores (FP32), pos (INT32, element 0), idx (INT32) | R, G, ratio, K, ncol.
// Row r sits at position pos[0] + r; cg = (pos + 1) / ratio groups are
// complete. When at most K are, all are taken; otherwise the K best, found by
// bisecting the order-preserving integer key of the K-th largest score, ties
// to the smaller index, written in ascending group order by block scans.
void build_qsa_select(Ctx& c, const std::vector<Value*>& p) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_red = kb.shared_alloc_f32(8);
    Value* s_scan = kb.shared_alloc_i32(kMoeBlock);
    Value* G = p[4];
    Value* ratio = p[5];
    Value* K = p[6];
    Value* ncol = p[7];
    Value* KR = c.b.build_mul(K, ratio);
    Value* Kf = kb.u32_to_f32(K);
    Value* pos0 = kb.load_i32(ptr_at(c, p[1], c.i32(0), 4));
    kb.for_range(kb.ctaid_x(), p[3], kb.nctaid_x(), [&](Value* r) {
        Value* pos = c.b.build_add(pos0, r);
        Value* cg = c.b.build_udiv(c.b.build_add(pos, c.i32(1)), ratio);
        Value* cgv = smin_i32(c, cg, G);
        Value* base = c.b.build_mul(r, G);
        Value* obase = c.b.build_mul(r, ncol);
        auto put = [&](Value* slot, Value* v) { kb.store_i32(ptr_at(c, p[2], c.b.build_add(obase, slot), 4), v); };

        // the incomplete group's positions, after the K groups' slots
        kb.for_range(tid, c.b.build_sub(ratio, c.i32(1)), block, [&](Value* t) {
            Value* at = c.b.build_add(c.b.build_mul(cg, ratio), t);
            put(c.b.build_add(KR, t), c.b.build_select(c.b.build_sle(at, pos), at, c.i32(-1)));
        });
        kb.if_then(c.b.build_sle(cgv, K), [&] {
            kb.for_range(tid, KR, block, [&](Value* j) {
                Value* s = c.b.build_udiv(j, ratio);
                put(j, c.b.build_select(c.b.build_slt(s, cgv), j, c.i32(-1)));
            });
        });
        kb.if_then(c.b.build_sgt(cgv, K), [&] {
            auto key = [&](Value* g) {
                Value* bits = c.b.build_bitcast_i32_f32(kb.load_f32(ptr_at(c, p[0], c.b.build_add(base, g), 4)));
                return c.b.build_select(c.b.build_sge(bits, c.i32(0)), bits, c.b.build_xor(bits, c.i32(0x7FFFFFFF)));
            };
            auto count_ge = [&](Value* x) {
                Value* part = kb.for_range_reduce(tid, cgv, block, c.f32(0.0f), [&](Value* g, Value* cur) {
                    return c.b.build_add(cur, c.b.build_select(c.b.build_sge(key(g), x), c.f32(1.0f), c.f32(0.0f)));
                });
                return emit_block_sum_f32(c, s_red, part);
            };
            Value* t0 = c.b.build_select(c.b.build_sge(count_ge(c.i32(0)), Kf), c.i32(0), c.i32(INT32_MIN));
            Value* T = kb.for_range_reduce(c.i32(0), c.i32(31), c.i32(1), t0, [&](Value* it, Value* cur) {
                Value* bit = c.b.build_shl(c.i32(1), c.b.build_sub(c.i32(30), it));
                Value* cand = c.b.build_or(cur, bit);
                return c.b.build_select(c.b.build_sge(count_ge(cand), Kf), cand, cur);
            });
            Value* need_eq = c.b.build_sub(Kf, count_ge(c.b.build_add(T, c.i32(1))));
            kb.for_range_reduce_n(c.i32(0), cgv, block, {c.i32(0), c.i32(0)},
                                  [&](Value* c0, const std::vector<Value*>& cur) {
                Value* g = c.b.build_add(c0, tid);
                Value* valid = c.b.build_slt(g, cgv);
                Value* kv = key(c.b.build_select(valid, g, c.i32(0)));
                Value* gt = c.b.build_and(valid, c.b.build_sgt(kv, T));
                Value* eq = c.b.build_and(valid, c.b.build_eq(kv, T));
                auto [eqx, eqt] = block_scan_i32(c, s_scan, select_i32(c, eq));
                Value* rank = kb.u32_to_f32(c.b.build_add(cur[1], eqx));
                Value* sel = c.b.build_or(gt, c.b.build_and(eq, c.b.build_slt(rank, need_eq)));
                auto [sx, st] = block_scan_i32(c, s_scan, select_i32(c, sel));
                kb.if_then(sel, [&] {
                    Value* slot = c.b.build_add(cur[0], sx);
                    kb.for_range(c.i32(0), ratio, c.i32(1), [&](Value* o) {
                        put(c.b.build_add(c.b.build_mul(slot, ratio), o), c.b.build_add(c.b.build_mul(g, ratio), o));
                    });
                });
                return std::vector<Value*>{c.b.build_add(cur[0], st), c.b.build_add(cur[1], eqt)};
            });
        });
        kb.sync();
    });
}

// Params: q, k, v, idx (INT32), o | R, n, nq, nkv, hd, ldq, ldk | scale.
// Scores and cache rows of a (row, head) staged in shared memory (n <= 4096).
void build_attn_indexed(Ctx& c, const std::vector<Value*>& p, Dtype dt) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_p = kb.shared_alloc_f32(kQsaMaxKeys);
    Value* s_id = kb.shared_alloc_i32(kQsaMaxKeys);
    Value* s_red = kb.shared_alloc_f32(8);
    Value* n = p[6];
    Value* nq = p[7];
    Value* hd = p[9];
    Value* ldq = p[10];
    Value* ldk = p[11];
    Value* grp = c.b.build_udiv(nq, p[8]);
    kb.for_range(kb.ctaid_x(), c.b.build_mul(p[5], nq), kb.nctaid_x(), [&](Value* rh) {
        Value* r = c.b.build_udiv(rh, nq);
        Value* h = c.b.build_sub(rh, c.b.build_mul(r, nq));
        Value* qb = c.b.build_add(c.b.build_mul(r, ldq), c.b.build_mul(h, hd));
        Value* kof = c.b.build_mul(c.b.build_udiv(h, grp), hd);
        Value* ib = c.b.build_mul(r, n);
        Value* mloc = kb.for_range_reduce(tid, n, block, c.f32(kNegMax), [&](Value* j, Value* cur) {
            Value* id = kb.load_i32(ptr_at(c, p[3], c.b.build_add(ib, j), 4));
            Value* ok = c.b.build_sge(id, c.i32(0));
            Value* kb0 = c.b.build_add(c.b.build_mul(c.b.build_select(ok, id, c.i32(0)), ldk), kof);
            Value* d = kb.for_range_reduce(c.i32(0), hd, c.i32(1), c.f32(0.0f), [&](Value* e, Value* acc) {
                return c.b.build_fma_f32(load_elem_dt(c, dt, p[0], c.b.build_add(qb, e)),
                                         load_elem_dt(c, dt, p[1], c.b.build_add(kb0, e)), acc);
            });
            Value* s = c.b.build_select(ok, c.b.build_mul(d, p[12]), c.f32(kNegMax));
            kb.shared_store_f32_indexed(s_p, j, s);
            kb.shared_store_i32_indexed(s_id, j, id);
            return kb.fmax(cur, s);
        });
        Value* m = emit_block_max_f32(c, s_red, mloc);
        Value* lpart = kb.for_range_reduce(tid, n, block, c.f32(0.0f), [&](Value* j, Value* cur) {
            Value* ok = c.b.build_sge(kb.shared_load_i32_indexed(s_id, j), c.i32(0));
            Value* e = c.b.build_select(ok, emit_exp(c, c.b.build_sub(kb.shared_load_f32_indexed(s_p, j), m)),
                                        c.f32(0.0f));
            kb.shared_store_f32_indexed(s_p, j, e);
            return c.b.build_add(cur, e);
        });
        Value* inv = c.b.build_sdiv(c.f32(1.0f), emit_block_sum_f32(c, s_red, lpart));
        kb.for_range(tid, hd, block, [&](Value* d) {
            Value* col = c.b.build_add(kof, d);
            Value* acc = kb.for_range_reduce(c.i32(0), n, c.i32(1), c.f32(0.0f), [&](Value* j, Value* cur) {
                Value* id = kb.shared_load_i32_indexed(s_id, j);
                Value* row = c.b.build_select(c.b.build_sge(id, c.i32(0)), id, c.i32(0));
                Value* v = load_elem_dt(c, dt, p[2], c.b.build_add(c.b.build_mul(row, ldk), col));
                return c.b.build_fma_f32(kb.shared_load_f32_indexed(s_p, j), v, cur);
            });
            store_elem_dt(c, dt, p[4], c.b.build_add(qb, d), c.b.build_mul(acc, inv));
        });
        kb.sync();
    });
}

}  // namespace brotensor::kernels
