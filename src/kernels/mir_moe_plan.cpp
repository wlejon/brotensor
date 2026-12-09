// The grouped expert linear's bookkeeping (gpu moe_linear's prefill path):
// the plan sorts the (row, slot) pairs by expert and cuts each expert's run
// into row tiles for the grouped quantized GEMM; the unsort puts the GEMM's
// rows back in pair order, SwiGLU applied on the way.
//
// The plan is three launches over segments of kMoeBlock pairs (one workgroup
// each, the segment's indices in shared memory, a thread per expert): count
// each expert's pairs in each segment, scan those into each segment's first
// slot per expert plus the tile table (one workgroup), then place the pairs.
// Sorted slot s holds pair perm[s] (pairs in order within an expert):
// xrow[s] = perm[s] / xdiv, inv[perm[s]] = s.

#include "mir_moe.h"

#include "mir_math.h"

namespace brotensor::kernels {

namespace {

// The workgroup's segment of Idx into s_idx; its length.
Value* load_segment(Ctx& c, Value* idx, Value* pairs, Value* s_idx) {
    auto& kb = c.kb;
    Value* seg0 = c.b.build_mul(kb.ctaid_x(), c.i32(static_cast<int>(kMoeBlock)));
    Value* rest = c.b.build_sub(pairs, seg0);
    Value* n = c.b.build_select(c.b.build_slt(rest, c.i32(static_cast<int>(kMoeBlock))), rest,
                                c.i32(static_cast<int>(kMoeBlock)));
    Value* tid = kb.tid_x();
    kb.if_then(c.b.build_slt(tid, n), [&] {
        kb.shared_store_i32_indexed(s_idx, tid, kb.load_i32(ptr_at(c, idx, c.b.build_add(seg0, tid), 4)));
    });
    kb.sync();
    return n;
}

}  // namespace

// Grid: one workgroup a segment. Params: Idx, cnt (segments x experts) | pairs, experts.
void build_moe_plan_count(Ctx& c, const std::vector<Value*>& p, Dtype) {
    auto& kb = c.kb;
    Value* s_idx = kb.shared_alloc_i32(kMoeBlock);
    Value *pairs = p[2], *E = p[3];
    Value* n = load_segment(c, p[0], pairs, s_idx);
    Value* row = c.b.build_mul(kb.ctaid_x(), E);
    kb.for_range(kb.tid_x(), E, c.i32(static_cast<int>(kMoeBlock)), [&](Value* e) {
        Value* k = kb.for_range_reduce(c.i32(0), n, c.i32(1), c.i32(0), [&](Value* i, Value* cur) {
            Value* hit = c.b.build_eq(kb.shared_load_i32_indexed(s_idx, i), e);
            return c.b.build_add(cur, c.b.build_select(hit, c.i32(1), c.i32(0)));
        });
        kb.store_i32(ptr_at(c, p[1], c.b.build_add(row, e), 4), k);
    });
}

// One workgroup. Params: cnt (in: counts, out: each segment's first slot per
// expert), tiles | segments, experts, bm, max_tiles. tiles[t] = (expert,
// first slot, end slot), the unused ones (0, 0, 0).
void build_moe_plan_scan(Ctx& c, const std::vector<Value*>& p, Dtype) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_cnt = kb.shared_alloc_i32(kMoePlanMaxExperts);
    Value* s_off = kb.shared_alloc_i32(kMoePlanMaxExperts);
    Value* s_toff = kb.shared_alloc_i32(kMoePlanMaxExperts + 1);
    Value *G = p[2], *E = p[3], *bm = p[4], *max_tiles = p[5];
    auto tiles_of = [&](Value* n) { return c.b.build_udiv(c.b.build_add(n, c.b.build_sub(bm, c.i32(1))), bm); };
    auto cnt_at = [&](Value* g, Value* e) { return ptr_at(c, p[0], c.b.build_add(c.b.build_mul(g, E), e), 4); };

    // per expert: each segment's count becomes its start within the expert
    kb.for_range(tid, E, block, [&](Value* e) {
        Value* n = kb.for_range_reduce(c.i32(0), G, c.i32(1), c.i32(0), [&](Value* g, Value* run) {
            Value* v = kb.load_i32(cnt_at(g, e));
            kb.store_i32(cnt_at(g, e), run);
            return c.b.build_add(run, v);
        });
        kb.shared_store_i32_indexed(s_cnt, e, n);
    });
    kb.sync();
    kb.if_then(c.b.build_eq(tid, c.i32(0)), [&] {
        auto tot = kb.for_range_reduce_n(c.i32(0), E, c.i32(1), {c.i32(0), c.i32(0)},
                                         [&](Value* e, const std::vector<Value*>& cur) {
            Value* n = kb.shared_load_i32_indexed(s_cnt, e);
            kb.shared_store_i32_indexed(s_off, e, cur[0]);
            kb.shared_store_i32_indexed(s_toff, e, cur[1]);
            return std::vector<Value*>{c.b.build_add(cur[0], n), c.b.build_add(cur[1], tiles_of(n))};
        });
        kb.shared_store_i32_indexed(s_toff, E, tot[1]);
    });
    kb.sync();
    kb.for_range(tid, E, block, [&](Value* e) {
        Value* off = kb.shared_load_i32_indexed(s_off, e);
        Value* n = kb.shared_load_i32_indexed(s_cnt, e);
        kb.for_range(c.i32(0), G, c.i32(1), [&](Value* g) {
            kb.store_i32(cnt_at(g, e), c.b.build_add(kb.load_i32(cnt_at(g, e)), off));
        });
        Value* t0 = kb.shared_load_i32_indexed(s_toff, e);
        kb.for_range(c.i32(0), tiles_of(n), c.i32(1), [&](Value* j) {
            Value* t3 = c.b.build_mul(c.b.build_add(t0, j), c.i32(3));
            Value* first = c.b.build_add(off, c.b.build_mul(j, bm));
            Value* end = c.b.build_add(first, bm);
            Value* last = c.b.build_add(off, n);
            kb.store_i32(ptr_at(c, p[1], t3, 4), e);
            kb.store_i32(ptr_at(c, p[1], c.b.build_add(t3, c.i32(1)), 4), first);
            kb.store_i32(ptr_at(c, p[1], c.b.build_add(t3, c.i32(2)), 4),
                         c.b.build_select(c.b.build_slt(end, last), end, last));
        });
    });
    Value* used = kb.shared_load_i32_indexed(s_toff, E);
    kb.for_range(c.b.build_add(used, tid), max_tiles, block, [&](Value* t) {
        Value* t3 = c.b.build_mul(t, c.i32(3));
        for (int f = 0; f < 3; ++f) kb.store_i32(ptr_at(c, p[1], c.b.build_add(t3, c.i32(f)), 4), c.i32(0));
    });
}

// Grid: one workgroup a segment. Params: Idx, cnt (first slots), xrow, inv | pairs, experts, xdiv.
void build_moe_plan_place(Ctx& c, const std::vector<Value*>& p, Dtype) {
    auto& kb = c.kb;
    Value* s_idx = kb.shared_alloc_i32(kMoeBlock);
    Value *pairs = p[4], *E = p[5], *xdiv = p[6];
    Value* n = load_segment(c, p[0], pairs, s_idx);
    Value* seg0 = c.b.build_mul(kb.ctaid_x(), c.i32(static_cast<int>(kMoeBlock)));
    Value* row = c.b.build_mul(kb.ctaid_x(), E);
    kb.for_range(kb.tid_x(), E, c.i32(static_cast<int>(kMoeBlock)), [&](Value* e) {
        Value* first = kb.load_i32(ptr_at(c, p[1], c.b.build_add(row, e), 4));
        kb.for_range_reduce(c.i32(0), n, c.i32(1), first, [&](Value* i, Value* s) {
            Value* hit = c.b.build_eq(kb.shared_load_i32_indexed(s_idx, i), e);
            kb.if_then(hit, [&] {
                Value* q = c.b.build_add(seg0, i);
                kb.store_i32(ptr_at(c, p[2], s, 4), c.b.build_udiv(q, xdiv));
                kb.store_i32(ptr_at(c, p[3], q, 4), s);
            });
            return c.b.build_add(s, c.b.build_select(hit, c.i32(1), c.i32(0)));
        });
    });
}

// Params: Ys (dt), inv (INT32), Y (dt) | pairs, out, ld (Ys's columns), swiglu.
// Y[q, j] = Ys[inv[q], j], or silu(Ys[inv[q], j]) * Ys[inv[q], out + j].
void build_moe_unsort(Ctx& c, const std::vector<Value*>& p, Dtype dt) {
    Value *out = p[4], *ld = p[5], *glu = p[6];
    emit_vec_grid_stride(c, c.b.build_mul(p[3], out), 1, kMoeBlock, [&](Value* i) {
        Value* q = c.b.build_udiv(i, out);
        Value* j = c.b.build_sub(i, c.b.build_mul(q, out));
        Value* row = c.b.build_mul(c.kb.load_i32(ptr_at(c, p[1], q, 4)), ld);
        Value* g = load_elem_dt(c, dt, p[0], c.b.build_add(row, j));
        Value* v = emit_if_else_values(
            c, c.b.build_ne(glu, c.i32(0)), {Type::f32()},
            [&]() -> std::vector<Value*> {
                Value* u = load_elem_dt(c, dt, p[0], c.b.build_add(row, c.b.build_add(out, j)));
                return {c.b.build_mul(c.b.build_mul(g, emit_sigmoid(c, g)), u)};
            },
            [&]() -> std::vector<Value*> { return {g}; })[0];
        store_elem_dt(c, dt, p[2], i, v);
    });
}

}  // namespace brotensor::kernels
