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
// One workgroup per (row, kv head), for the nq / nkv query heads it serves
// (their queries in s_q, their outputs kQsaOutsPerThread a thread): the
// listed rows a tile at a time, keys then values staged in s_kv, with an
// online softmax per head. A tile listing no row (padding) is skipped.
void build_attn_indexed(Ctx& c, const std::vector<Value*>& p, Dtype dt, bool vec8) {
    auto& kb = c.kb;
    constexpr int kOuts = static_cast<int>(kQsaOutsPerThread);
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* sub = c.b.build_lshr(tid, c.i32(3));
    Value* ln = c.b.build_and(tid, c.i32(7));
    Value* s_q = kb.shared_alloc_f32(kQsaMaxGroupDim);
    Value* s_kv = kb.shared_alloc_f32(kQsaTileFloats);
    Value* s_p = kb.shared_alloc_f32(kQsaMaxScores);
    Value* s_id = kb.shared_alloc_i32(kQsaMaxTileKeys);
    Value* s_m = kb.shared_alloc_f32(kQsaMaxGroup);
    Value* s_l = kb.shared_alloc_f32(kQsaMaxGroup);
    Value* s_corr = kb.shared_alloc_f32(kQsaMaxGroup);
    Value *n = p[6], *nq = p[7], *nkv = p[8], *hd = p[9], *ldq = p[10], *ldk = p[11];
    Value* grp = smin_i32(c, c.b.build_udiv(nq, nkv), c.i32(static_cast<int>(kQsaMaxGroup)));
    Value* G = smin_i32(c, c.b.build_mul(grp, hd), c.i32(static_cast<int>(kQsaMaxGroupDim)));  // the block's outputs
    Value* hd_pad = c.b.build_add(hd, c.i32(8));                                 // bank-conflict-free s_kv row stride
    Value* T = smin_i32(c, c.b.build_udiv(c.i32(static_cast<int>(kQsaTileFloats)), hd_pad),
                        c.i32(static_cast<int>(kQsaMaxTileKeys)));               // rows a tile
    Value* hd8 = vec8 ? c.b.build_lshr(hd, c.i32(3)) : nullptr;
    // this thread's outputs: o = tid + k * block, head o / hd, dim o % hd
    std::vector<Value*> o_h(kOuts), o_d(kOuts), o_ok(kOuts);
    for (int k = 0; k < kOuts; ++k) {
        Value* o = c.b.build_add(tid, c.i32(k * static_cast<int>(kMoeBlock)));
        o_ok[k] = c.b.build_slt(o, G);
        Value* oc = c.b.build_select(o_ok[k], o, c.i32(0));
        o_h[k] = c.b.build_and(c.b.build_udiv(oc, hd), c.i32(static_cast<int>(kQsaMaxGroup - 1)));
        o_d[k] = c.b.build_sub(oc, c.b.build_mul(o_h[k], hd));
    }
    kb.for_range(kb.ctaid_x(), c.b.build_mul(p[5], nkv), kb.nctaid_x(), [&](Value* rk) {
        Value* r = c.b.build_udiv(rk, nkv);
        Value* kh = c.b.build_sub(rk, c.b.build_mul(r, nkv));
        Value* qb = c.b.build_add(c.b.build_mul(r, ldq), c.b.build_mul(c.b.build_mul(kh, grp), hd));
        Value* kof = c.b.build_mul(kh, hd);
        Value* ib = c.b.build_mul(r, n);
        kb.for_range(tid, G, block, [&](Value* o) {
            kb.shared_store_f32_indexed(s_q, o, c.b.build_mul(load_elem_dt(c, dt, p[0], c.b.build_add(qb, o)), p[12]));
        });
        kb.if_then(c.b.build_slt(tid, grp), [&] {
            kb.shared_store_f32_indexed(s_m, tid, c.f32(kNegMax));
            kb.shared_store_f32_indexed(s_l, tid, c.f32(0.0f));
        });
        // a tile of the listed rows of K or V into padded s_kv (zeros for padding)
        auto stage = [&](Value* src, Value* cnt) {
            if (vec8 && dt != Dtype::FP32) {
                kb.for_range(tid, c.b.build_mul(cnt, hd8), block, [&](Value* e) {
                    Value* j = c.b.build_udiv(e, hd8);
                    Value* d8 = c.b.build_sub(e, c.b.build_mul(j, hd8));
                    Value* d = c.b.build_shl(d8, c.i32(3));
                    Value* id = kb.shared_load_i32_indexed(s_id, j);
                    Value* ok = c.b.build_sge(id, c.i32(0));
                    auto vals = emit_if_else_values(
                        c, ok, std::vector<Type>(8, Type::f32()),
                        [&]() -> std::vector<Value*> {
                            Value* at = c.b.build_add(c.b.build_mul(id, ldk), c.b.build_add(kof, d));
                            return load_lanes(c, dt, 8, ptr_at(c, src, at, 2));
                        },
                        [&]() -> std::vector<Value*> { return std::vector<Value*>(8, c.f32(0.0f)); });
                    Value* sbase = c.b.build_add(c.b.build_mul(j, hd_pad), d);
                    for (int lane = 0; lane < 8; ++lane) {
                        kb.shared_store_f32_indexed(s_kv, c.b.build_add(sbase, c.i32(lane)), vals[static_cast<std::size_t>(lane)]);
                    }
                });
            } else {
                kb.for_range(tid, c.b.build_mul(cnt, hd), block, [&](Value* e) {
                    Value* j = c.b.build_udiv(e, hd);
                    Value* d = c.b.build_sub(e, c.b.build_mul(j, hd));
                    Value* id = kb.shared_load_i32_indexed(s_id, j);
                    Value* ok = c.b.build_sge(id, c.i32(0));
                    Value* at = c.b.build_add(c.b.build_mul(c.b.build_select(ok, id, c.i32(0)), ldk), c.b.build_add(kof, d));
                    Value* sidx = c.b.build_add(c.b.build_mul(j, hd_pad), d);
                    kb.shared_store_f32_indexed(s_kv, sidx, c.b.build_select(ok, load_elem_dt(c, dt, src, at), c.f32(0.0f)));
                });
            }
        };
        std::vector<Value*> zero(kOuts, c.f32(0.0f));
        std::vector<Type> ftypes(kOuts, Type::f32());
        auto acc = kb.for_range_reduce_n(c.i32(0), n, T, zero, [&](Value* t0, const std::vector<Value*>& cur) {
            Value* rest = c.b.build_sub(n, t0);
            Value* cnt = c.b.build_select(c.b.build_slt(rest, T), rest, T);
            kb.sync();  // the previous tile's readers are done
            kb.if_then(c.b.build_slt(tid, cnt), [&] {
                kb.shared_store_i32_indexed(s_id, tid, kb.load_i32(ptr_at(c, p[3], c.b.build_add(ib, c.b.build_add(t0, tid)), 4)));
            });
            kb.sync();
            Value* any = kb.for_range_reduce(c.i32(0), cnt, c.i32(1), c.i32(0), [&](Value* j, Value* a) {
                return c.b.build_or(a, c.b.build_select(c.b.build_sge(kb.shared_load_i32_indexed(s_id, j), c.i32(0)),
                                                        c.i32(1), c.i32(0)));
            });
            return emit_if_else_values(
                c, c.b.build_ne(any, c.i32(0)), ftypes,
                [&]() -> std::vector<Value*> {
                    stage(p[1], cnt);
                    kb.sync();
                    // scores (head h, row j) into s_p[h * T + j]: 8 lanes per (h, j), 32 pairs per iteration
                    Value* n_pairs = c.b.build_mul(grp, cnt);
                    kb.for_range(c.i32(0), n_pairs, c.i32(32), [&](Value* x0) {
                        Value* x = c.b.build_add(x0, sub);
                        Value* active_x = c.b.build_slt(x, n_pairs);
                        Value* xs = c.b.build_select(active_x, x, c.i32(0));
                        Value* h = c.b.build_udiv(xs, cnt);
                        Value* j = c.b.build_sub(xs, c.b.build_mul(h, cnt));
                        Value* ok = c.b.build_and(active_x, c.b.build_sge(kb.shared_load_i32_indexed(s_id, j), c.i32(0)));
                        Value* part = emit_if_else_values(
                            c, ok, {Type::f32()},
                            [&]() -> std::vector<Value*> {
                                Value* qh = c.b.build_mul(h, hd);
                                Value* kj = c.b.build_mul(j, hd_pad);
                                return {kb.for_range_reduce(ln, hd, c.i32(8), c.f32(0.0f), [&](Value* d, Value* a) {
                                    return c.b.build_fma_f32(kb.shared_load_f32_indexed(s_q, c.b.build_add(qh, d)),
                                                             kb.shared_load_f32_indexed(s_kv, c.b.build_add(kj, d)), a);
                                })};
                            },
                            [&]() -> std::vector<Value*> { return {c.f32(0.0f)}; })[0];
                        Value* dot = c.b.build_add(part, kb.shfl_bfly_f32(part, 4));
                        dot = c.b.build_add(dot, kb.shfl_bfly_f32(dot, 2));
                        dot = c.b.build_add(dot, kb.shfl_bfly_f32(dot, 1));
                        kb.if_then(c.b.build_and(active_x, c.b.build_eq(ln, c.i32(0))), [&] {
                            kb.shared_store_f32_indexed(s_p, c.b.build_add(c.b.build_mul(h, T), j),
                                                        c.b.build_select(ok, dot, c.f32(kNegMax)));
                        });
                    });
                    kb.sync();
                    // per head: 8-lane-parallel online softmax (running max, sum, tile weights)
                    kb.for_range(c.i32(0), grp, c.i32(32), [&](Value* h0) {
                        Value* h = c.b.build_add(h0, sub);
                        Value* active_h = c.b.build_slt(h, grp);
                        Value* hs = c.b.build_and(c.b.build_select(active_h, h, c.i32(0)),
                                                  c.i32(static_cast<int>(kQsaMaxGroup - 1)));
                        Value* pb = c.b.build_mul(hs, T);
                        Value* mold = kb.shared_load_f32_indexed(s_m, hs);
                        Value* mx_part = kb.for_range_reduce(ln, cnt, c.i32(8), mold, [&](Value* j, Value* a) {
                            return kb.fmax(a, kb.shared_load_f32_indexed(s_p, c.b.build_add(pb, j)));
                        });
                        Value* mx = kb.fmax(mx_part, kb.shfl_bfly_f32(mx_part, 4));
                        mx = kb.fmax(mx, kb.shfl_bfly_f32(mx, 2));
                        mx = kb.fmax(mx, kb.shfl_bfly_f32(mx, 1));
                        Value* sum_part = emit_if_else_values(
                            c, active_h, {Type::f32()},
                            [&]() -> std::vector<Value*> {
                                return {kb.for_range_reduce(ln, cnt, c.i32(8), c.f32(0.0f), [&](Value* j, Value* a) {
                                    Value* at = c.b.build_add(pb, j);
                                    Value* s = kb.shared_load_f32_indexed(s_p, at);
                                    Value* w = c.b.build_select(c.b.build_sgt(s, c.f32(-1e37f)),
                                                                emit_exp(c, c.b.build_sub(s, mx)), c.f32(0.0f));
                                    kb.shared_store_f32_indexed(s_p, at, w);
                                    return c.b.build_add(a, w);
                                })};
                            },
                            [&]() -> std::vector<Value*> { return {c.f32(0.0f)}; })[0];
                        Value* sum = c.b.build_add(sum_part, kb.shfl_bfly_f32(sum_part, 4));
                        sum = c.b.build_add(sum, kb.shfl_bfly_f32(sum, 2));
                        sum = c.b.build_add(sum, kb.shfl_bfly_f32(sum, 1));
                        kb.if_then(c.b.build_and(active_h, c.b.build_eq(ln, c.i32(0))), [&] {
                            Value* corr = c.b.build_select(c.b.build_sgt(mold, c.f32(-1e37f)),
                                                           emit_exp(c, c.b.build_sub(mold, mx)), c.f32(0.0f));
                            kb.shared_store_f32_indexed(s_corr, hs, corr);
                            kb.shared_store_f32_indexed(s_m, hs, mx);
                            kb.shared_store_f32_indexed(
                                s_l, hs, c.b.build_fma_f32(kb.shared_load_f32_indexed(s_l, hs), corr, sum));
                        });
                    });
                    kb.sync();
                    stage(p[2], cnt);
                    kb.sync();
                    std::vector<Value*> next(kOuts);
                    for (int k = 0; k < kOuts; ++k) {
                        next[k] = emit_if_else_values(
                            c, o_ok[k], {Type::f32()},
                            [&]() -> std::vector<Value*> {
                                Value* pb = c.b.build_mul(o_h[k], T);
                                Value* a0 = c.b.build_mul(cur[k], kb.shared_load_f32_indexed(s_corr, o_h[k]));
                                return {kb.for_range_reduce(c.i32(0), cnt, c.i32(1), a0, [&](Value* j, Value* a) {
                                    return c.b.build_fma_f32(
                                        kb.shared_load_f32_indexed(s_p, c.b.build_add(pb, j)),
                                        kb.shared_load_f32_indexed(s_kv, c.b.build_add(c.b.build_mul(j, hd_pad), o_d[k])),
                                        a);
                                })};
                            },
                            [&]() -> std::vector<Value*> { return {cur[k]}; })[0];
                    }
                    return next;
                },
                [&]() -> std::vector<Value*> { return cur; });
        });
        for (int k = 0; k < kOuts; ++k) {
            kb.if_then(o_ok[k], [&] {
                Value* l = kb.shared_load_f32_indexed(s_l, o_h[k]);
                Value* inv = c.b.build_select(c.b.build_sgt(l, c.f32(0.0f)), c.b.build_sdiv(c.f32(1.0f), l), c.f32(0.0f));
                Value* o = c.b.build_add(c.b.build_mul(o_h[k], hd), o_d[k]);
                store_elem_dt(c, dt, p[4], c.b.build_add(qb, o), c.b.build_mul(acc[k], inv));
            });
        }
        kb.sync();
    });
}

}  // namespace brotensor::kernels
