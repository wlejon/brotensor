#include "mir_topk.h"

#include "mir_math.h"

#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace brotensor::kernels {

namespace {

Value* beats(Ctx& c, Value* a, Value* ia, Value* b, Value* ib) {
    return c.b.build_select(c.b.build_ne(a, b), c.b.build_sgt(a, b), c.b.build_ult(ia, ib));
}

std::pair<Value*, Value*> merge2(Ctx& c, Value* a1, Value* a2, Value* b1, Value* b2) {
    Value* b1_wins = c.b.build_sgt(b1, a1);
    return {c.b.build_select(b1_wins, b1, a1),
            c.b.build_select(b1_wins, c.kb.fmax(a1, b2), c.kb.fmax(a2, b1))};
}

}  // namespace

brass::Function* build_topk_mir(brass::Module& mod, std::uint32_t mode, Dtype dt) {
    const std::string name = "mir_topk_" + std::to_string(mode) + "_dt" + std::to_string(static_cast<int>(dt));
    auto* fn = mod.create_function(
        name, Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32(), Type::i32()});
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    Value *x = p[0], *vals = p[1], *idx = p[2], *off = p[3];
    Value *cols = p[5], *k = p[6], *nseg = p[7];
    Value* tid = c.kb.tid_x();

    // Ranks element i of the `ncols` starting at x[base] by counting the
    // elements that beat it; the k best land in output row `out_row` in rank
    // order. `pad`: slots past a range shorter than k get -inf (index 0).
    auto rank_select = [&](Value* base, Value* ncols, Value* out_row, bool pad) {
        Value* sv = c.kb.shared_alloc_f32(256);
        Value* i = c.kb.global_tid_x();
        Value* live = c.b.build_ult(i, ncols);
        Value* v = emit_if_else_values(
            c, live, {Type::f32()},
            [&]() -> std::vector<Value*> { return {load_elem_dt(c, dt, x, c.b.build_add(base, i))}; },
            [&]() -> std::vector<Value*> { return {c.f32(0.0f)}; })[0];

        Value* block_sz = c.i32(256);
        Value* rank = c.kb.for_range_reduce(c.i32(0), ncols, block_sz, c.i32(0), [&](Value* j0, Value* r_acc) {
            c.kb.sync();
            Value* j = c.b.build_add(j0, tid);
            c.kb.if_then(c.b.build_ult(j, ncols), [&] {
                c.kb.shared_store_f32_indexed(sv, tid, load_elem_dt(c, dt, x, c.b.build_add(base, j)));
            });
            c.kb.sync();
            Value* rem = c.b.build_sub(ncols, j0);
            Value* n = c.b.build_select(c.b.build_ult(rem, block_sz), rem, block_sz);
            return c.kb.for_range_reduce(c.i32(0), n, c.i32(1), r_acc, [&](Value* t, Value* cur_r) {
                Value* svt = c.kb.shared_load_f32_indexed(sv, t);
                Value* win = beats(c, svt, c.b.build_add(j0, t), v, i);
                return c.b.build_add(cur_r, c.b.build_select(win, c.i32(1), c.i32(0)));
            });
        });

        Value* row_off = c.b.build_mul(out_row, k);
        c.kb.if_then(c.b.build_and(live, c.b.build_ult(rank, k)), [&] {
            Value* out_idx = c.b.build_add(row_off, rank);
            c.kb.store_f32(ptr_at(c, vals, out_idx, 4), v);
            c.kb.store_i32(ptr_at(c, idx, out_idx, 4), i);
        });
        if (pad) {
            c.kb.if_then(c.b.build_and(c.b.build_not(live), c.b.build_ult(i, k)), [&] {
                Value* out_idx = c.b.build_add(row_off, i);
                c.kb.store_f32(ptr_at(c, vals, out_idx, 4), c.f32(-std::numeric_limits<float>::infinity()));
                c.kb.store_i32(ptr_at(c, idx, out_idx, 4), c.i32(0));
            });
        }
    };

    if (mode == 0u) {
        Value* r = c.kb.ctaid_y();
        rank_select(c.b.build_mul(r, cols), cols, r, false);
    } else if (mode == 3u) {
        // Segmented: row r' = r * nseg + s ranks columns [s * L, s * L + L) of
        // row r (L = the `rows` parameter), the last segment possibly short.
        Value* seg_len = p[4];
        Value* rp = c.kb.ctaid_y();
        Value* r = c.b.build_udiv(rp, nseg);
        Value* s = c.b.build_umod(rp, nseg);
        Value* start = c.b.build_mul(s, seg_len);
        Value* rem = c.b.build_sub(cols, start);
        Value* ncols = c.b.build_select(c.b.build_ult(rem, seg_len), rem, seg_len);
        rank_select(c.b.build_add(c.b.build_mul(r, cols), start), ncols, rp, true);
    } else if (mode == 4u) {
        // Segmented, small k: one 256-thread block per row r' = r * nseg + s
        // takes the k best of columns [s * L, s * L + L) of row r (L = the
        // `rows` parameter, <= kTopkSelectSeg) by k rounds of a block argmax
        // over the segment held in shared memory, each round's winner marked
        // taken: ~k * L work where rank_select's is L^2. Ties go to the lower
        // column; slots past a segment shorter than k get -inf (index 0).
        Value* seg_len = p[4];
        Value* rp = c.kb.ctaid_y();
        Value* r = c.b.build_udiv(rp, nseg);
        Value* s = c.b.build_umod(rp, nseg);
        Value* start = c.b.build_mul(s, seg_len);
        Value* rem = c.b.build_sub(cols, start);
        Value* ncols = c.b.build_select(c.b.build_ult(rem, seg_len), rem, seg_len);
        Value* base = c.b.build_add(c.b.build_mul(r, cols), start);
        Value* block_sz = c.i32(256);
        Value* sv = c.kb.shared_alloc_f32(kTopkSelectSeg);
        Value* staken = c.kb.shared_alloc_i32(kTopkSelectSeg);
        Value* rv = c.kb.shared_alloc_f32(256);
        Value* ri = c.kb.shared_alloc_i32(256);
        c.kb.for_range(tid, ncols, block_sz, [&](Value* j) {
            c.kb.shared_store_f32_indexed(sv, j, load_elem_dt(c, dt, x, c.b.build_add(base, j)));
            c.kb.shared_store_i32_indexed(staken, j, c.i32(0));
        });
        c.kb.sync();
        Value* row_off = c.b.build_mul(rp, k);
        Value* none = c.i32(0x7fffffff);
        c.kb.for_range(c.i32(0), k, c.i32(1), [&](Value* t) {
            auto best = c.kb.for_range_reduce_n(
                tid, ncols, block_sz, {c.f32(-std::numeric_limits<float>::infinity()), none},
                [&](Value* j, const std::vector<Value*>& cur) -> std::vector<Value*> {
                    Value* v = c.kb.shared_load_f32_indexed(sv, j);
                    Value* free = c.b.build_eq(c.kb.shared_load_i32_indexed(staken, j), c.i32(0));
                    Value* win = c.b.build_and(free, beats(c, v, j, cur[0], cur[1]));
                    return {c.b.build_select(win, v, cur[0]), c.b.build_select(win, j, cur[1])};
                });
            c.kb.shared_store_f32_indexed(rv, tid, best[0]);
            c.kb.shared_store_i32_indexed(ri, tid, best[1]);
            c.kb.sync();
            for (int w = 128; w > 0; w >>= 1) {
                c.kb.if_then(c.b.build_ult(tid, c.i32(w)), [&] {
                    Value* mate = c.b.build_add(tid, c.i32(w));
                    Value* bv = c.kb.shared_load_f32_indexed(rv, mate);
                    Value* bi = c.kb.shared_load_i32_indexed(ri, mate);
                    Value* av = c.kb.shared_load_f32_indexed(rv, tid);
                    Value* ai = c.kb.shared_load_i32_indexed(ri, tid);
                    c.kb.if_then(beats(c, bv, bi, av, ai), [&] {
                        c.kb.shared_store_f32_indexed(rv, tid, bv);
                        c.kb.shared_store_i32_indexed(ri, tid, bi);
                    });
                });
                c.kb.sync();
            }
            c.kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
                Value* bv = c.kb.shared_load_f32_indexed(rv, c.i32(0));
                Value* bi = c.kb.shared_load_i32_indexed(ri, c.i32(0));
                Value* found = c.b.build_ult(bi, ncols);
                Value* out_idx = c.b.build_add(row_off, t);
                c.kb.store_f32(ptr_at(c, vals, out_idx, 4),
                               c.b.build_select(found, bv, c.f32(-std::numeric_limits<float>::infinity())));
                c.kb.store_i32(ptr_at(c, idx, out_idx, 4), c.b.build_select(found, bi, c.i32(0)));
                c.kb.if_then(found, [&] { c.kb.shared_store_i32_indexed(staken, bi, c.i32(1)); });
            });
            c.kb.sync();
        });
    } else if (mode == 5u || mode == 6u) {
        // Softmax of long rows, a block per segment (as mode 4's layout).
        // Mode 5: segment r' = r * nseg + s's online (max, sum of exp) into
        // vals[2 r'], vals[2 r' + 1]. Mode 6: folds row r's nseg partials
        // (idx, FP32) into its (max, sum) and writes y = exp(x - max) / sum
        // over the segment into vals (dtype `dt`).
        Value* seg_len = p[4];
        Value* rp = c.kb.ctaid_y();
        Value* r = c.b.build_udiv(rp, nseg);
        Value* s = c.b.build_umod(rp, nseg);
        Value* start = c.b.build_mul(s, seg_len);
        Value* rem = c.b.build_sub(cols, start);
        Value* ncols = c.b.build_select(c.b.build_ult(rem, seg_len), rem, seg_len);
        Value* base = c.b.build_add(c.b.build_mul(r, cols), start);
        Value* block_sz = c.i32(256);
        Value* lowest = c.f32(-3.4028234663852886e38f);
        Value* rm = c.kb.shared_alloc_f32(256);
        Value* rs = c.kb.shared_alloc_f32(256);
        // (m, s) += (m2, s2), in the log-sum-exp sense.
        auto fold = [&](Value* m, Value* sm, Value* m2, Value* s2) -> std::pair<Value*, Value*> {
            Value* mx = c.kb.fmax(m, m2);
            Value* sum = c.b.build_add(c.b.build_mul(sm, emit_exp(c, c.b.build_sub(m, mx))),
                                       c.b.build_mul(s2, emit_exp(c, c.b.build_sub(m2, mx))));
            return {mx, sum};
        };
        // The block's (m, s) from each thread's, left in rm[0], rs[0].
        auto block_fold = [&](Value* m, Value* sm) {
            c.kb.shared_store_f32_indexed(rm, tid, m);
            c.kb.shared_store_f32_indexed(rs, tid, sm);
            c.kb.sync();
            for (int w = 128; w > 0; w >>= 1) {
                c.kb.if_then(c.b.build_ult(tid, c.i32(w)), [&] {
                    Value* mate = c.b.build_add(tid, c.i32(w));
                    auto [fm, fs] = fold(c.kb.shared_load_f32_indexed(rm, tid), c.kb.shared_load_f32_indexed(rs, tid),
                                         c.kb.shared_load_f32_indexed(rm, mate), c.kb.shared_load_f32_indexed(rs, mate));
                    c.kb.shared_store_f32_indexed(rm, tid, fm);
                    c.kb.shared_store_f32_indexed(rs, tid, fs);
                });
                c.kb.sync();
            }
        };
        if (mode == 5u) {
            auto acc = c.kb.for_range_reduce_n(
                tid, ncols, block_sz, {lowest, c.f32(0.0f)},
                [&](Value* j, const std::vector<Value*>& cur) -> std::vector<Value*> {
                    Value* v = load_elem_dt(c, dt, x, c.b.build_add(base, j));
                    auto [fm, fs] = fold(cur[0], cur[1], c.kb.fmax(v, lowest), c.f32(1.0f));
                    return {fm, fs};
                });
            block_fold(acc[0], acc[1]);
            c.kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
                Value* o = c.b.build_mul(rp, c.i32(2));
                c.kb.store_f32(ptr_at(c, vals, o, 4), c.kb.shared_load_f32_indexed(rm, c.i32(0)));
                c.kb.store_f32(ptr_at(c, vals, c.b.build_add(o, c.i32(1)), 4), c.kb.shared_load_f32_indexed(rs, c.i32(0)));
            });
        } else {
            Value* first = c.b.build_mul(r, nseg);
            auto acc = c.kb.for_range_reduce_n(
                tid, nseg, block_sz, {lowest, c.f32(0.0f)},
                [&](Value* q, const std::vector<Value*>& cur) -> std::vector<Value*> {
                    Value* o = c.b.build_mul(c.b.build_add(first, q), c.i32(2));
                    auto [fm, fs] = fold(cur[0], cur[1], c.kb.load_f32(ptr_at(c, idx, o, 4)),
                                         c.kb.load_f32(ptr_at(c, idx, c.b.build_add(o, c.i32(1)), 4)));
                    return {fm, fs};
                });
            block_fold(acc[0], acc[1]);
            Value* mx = c.kb.shared_load_f32_indexed(rm, c.i32(0));
            Value* inv = c.b.build_sdiv(c.f32(1.0f), c.kb.fmax(c.kb.shared_load_f32_indexed(rs, c.i32(0)), c.f32(1e-30f)));
            c.kb.for_range(tid, ncols, block_sz, [&](Value* j) {
                Value* at = c.b.build_add(base, j);
                Value* v = load_elem_dt(c, dt, x, at);
                store_elem_dt(c, dt, vals, at, c.b.build_mul(emit_exp(c, c.b.build_sub(v, mx)), inv));
            });
        }
    } else if (mode == 2u) {
        // Remap after the segmented pass: idx[t] := local index of the
        // winner at position off[t] among row r's nseg * k segment winners
        // (x, INT32), plus its segment's start (segment = position / k,
        // segment length = cols).
        Value* t = c.kb.global_tid_x();
        Value* rows = p[4];
        c.kb.if_then(c.b.build_ult(t, c.b.build_mul(rows, k)), [&] {
            Value* r = c.b.build_udiv(t, k);
            Value* pos = c.kb.load_i32(ptr_at(c, off, t, 4));
            Value* seg = c.b.build_udiv(pos, k);
            Value* src = c.b.build_add(c.b.build_mul(c.b.build_mul(r, nseg), k), pos);
            Value* local = c.kb.load_i32(ptr_at(c, x, src, 4));
            c.kb.store_i32(ptr_at(c, idx, t, 4), c.b.build_add(local, c.b.build_mul(seg, cols)));
        });
    } else {
        Value* scratch8 = c.kb.shared_alloc_f32(8);
        Value* s1 = c.kb.shared_alloc_f32(256);
        Value* s2 = c.kb.shared_alloc_f32(256);
        Value* block_sz = c.i32(256);

        c.kb.for_range(c.kb.ctaid_x(), nseg, c.kb.nctaid_x(), [&](Value* s) {
            Value* raw_a = c.kb.load_i32(ptr_at(c, off, s, 4));
            Value* raw_b = c.kb.load_i32(ptr_at(c, off, c.b.build_add(s, c.i32(1)), 4));
            Value* a = clamp_i32(c, raw_a, c.i32(0), cols);
            Value* b = clamp_i32(c, raw_b, a, cols);
            Value* non_empty = c.b.build_sgt(b, a);
            Value* start_i = c.b.build_add(a, tid);

            Value* mx_loc = c.kb.for_range_reduce(
                start_i, b, block_sz, c.f32(-3.4028234663852886e38f),
                [&](Value* i, Value* mx) { return c.kb.fmax(mx, load_elem_dt(c, dt, x, i)); });
            Value* mx = emit_block_max_f32(c, scratch8, mx_loc);

            Value* sum_loc = c.kb.for_range_reduce(start_i, b, block_sz, c.f32(0.0f), [&](Value* i, Value* sm) {
                return c.b.build_add(sm, emit_exp(c, c.b.build_sub(load_elem_dt(c, dt, x, i), mx)));
            });
            Value* sum = emit_block_sum_f32(c, scratch8, sum_loc);
            Value* safe_sum = c.b.build_select(non_empty, sum, c.f32(1.0f));

            auto acc = c.kb.for_range_reduce_n(
                start_i, b, block_sz, {c.f32(0.0f), c.f32(0.0f), c.f32(0.0f)},
                [&](Value* i, const std::vector<Value*>& cur) -> std::vector<Value*> {
                    Value* pr = c.b.build_sdiv(
                        emit_exp(c, c.b.build_sub(load_elem_dt(c, dt, x, i), mx)), safe_sum);
                    Value* ent = c.b.build_sub(
                        cur[2], c.b.build_mul(pr, emit_log(c, c.kb.fmax(pr, c.f32(1e-9f)))));
                    auto [nt1, nt2] = merge2(c, cur[0], cur[1], pr, c.f32(0.0f));
                    return {nt1, nt2, ent};
                });

            Value* ent_tot = emit_block_sum_f32(c, scratch8, acc[2]);
            c.kb.shared_store_f32_indexed(s1, tid, acc[0]);
            c.kb.shared_store_f32_indexed(s2, tid, acc[1]);
            c.kb.sync();
            for (int w = 128; w > 0; w >>= 1) {
                c.kb.if_then(c.b.build_ult(tid, c.i32(w)), [&] {
                    Value* mate = c.b.build_add(tid, c.i32(w));
                    auto [na1, na2] = merge2(
                        c, c.kb.shared_load_f32_indexed(s1, tid), c.kb.shared_load_f32_indexed(s2, tid),
                        c.kb.shared_load_f32_indexed(s1, mate), c.kb.shared_load_f32_indexed(s2, mate));
                    c.kb.shared_store_f32_indexed(s1, tid, na1);
                    c.kb.shared_store_f32_indexed(s2, tid, na2);
                });
                c.kb.sync();
            }

            Value* o = c.b.build_mul(s, c.i32(4));
            c.kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
                Value* top1 = c.kb.shared_load_f32_indexed(s1, c.i32(0));
                Value* top2 = c.kb.shared_load_f32_indexed(s2, c.i32(0));
                Value* len_f = c.kb.i32_to_f32(c.b.build_sub(b, a));
                Value* kk = c.kb.fmax(c.f32(2.0f), len_f);
                Value* out0 = c.b.build_select(non_empty, top1, c.f32(0.0f));
                Value* out1 = c.b.build_select(non_empty, c.b.build_sub(top1, top2), c.f32(0.0f));
                Value* out2 = c.b.build_select(non_empty, c.b.build_sdiv(ent_tot, emit_log(c, kk)), c.f32(0.0f));
                Value* out3 = c.b.build_select(non_empty, c.b.build_sdiv(kk, c.f32(255.0f)), c.f32(0.0f));
                store_elem_dt(c, dt, vals, o, out0);
                store_elem_dt(c, dt, vals, c.b.build_add(o, c.i32(1)), out1);
                store_elem_dt(c, dt, vals, c.b.build_add(o, c.i32(2)), out2);
                store_elem_dt(c, dt, vals, c.b.build_add(o, c.i32(3)), out3);
            });
            c.kb.sync();
        });
    }

    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace brotensor::kernels
