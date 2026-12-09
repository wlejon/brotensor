// The grouped expert linear's bookkeeping (gpu moe_linear's prefill path):
// the plan sorts the (row, slot) pairs by expert and cuts each expert's run
// into row tiles for the grouped quantized GEMM; the unsort puts the GEMM's
// rows back in pair order, SwiGLU applied on the way.

#include "mir_moe.h"

#include "mir_math.h"

namespace brotensor::kernels {

// One workgroup. Params: Idx (pairs INT32), xrow, inv, tiles (INT32) |
// pairs, experts, xdiv, bm, max_tiles. Sorted slot s holds pair perm[s]
// (pairs in order within an expert): xrow[s] = perm[s] / xdiv, inv[perm[s]]
// = s; tiles[t] = (expert, first slot, end slot), the unused ones (0, 0, 0).
void build_moe_plan(Ctx& c, const std::vector<Value*>& p, Dtype) {
    auto& kb = c.kb;
    Value* tid = kb.tid_x();
    Value* block = c.i32(static_cast<int>(kMoeBlock));
    Value* s_cnt = kb.shared_alloc_i32(kMoePlanMaxExperts);
    Value* s_off = kb.shared_alloc_i32(kMoePlanMaxExperts);
    Value* s_toff = kb.shared_alloc_i32(kMoePlanMaxExperts + 1);
    Value* s_idx = kb.shared_alloc_i32(kMoePlanChunk);
    Value *pairs = p[4], *E = p[5], *xdiv = p[6], *bm = p[7], *max_tiles = p[8];
    Value* chunk = c.i32(static_cast<int>(kMoePlanChunk));
    auto tiles_of = [&](Value* n) { return c.b.build_udiv(c.b.build_add(n, c.b.build_sub(bm, c.i32(1))), bm); };
    // Idx a chunk at a time through shared memory; body(c0, n) per chunk,
    // each thread then scanning s_idx[0, n) for its experts
    auto chunks = [&](const std::function<void(Value*, Value*)>& body) {
        kb.for_range(c.i32(0), pairs, chunk, [&](Value* c0) {
            Value* rest = c.b.build_sub(pairs, c0);
            Value* n = c.b.build_select(c.b.build_slt(rest, chunk), rest, chunk);
            kb.sync();
            kb.for_range(tid, n, block, [&](Value* i) {
                kb.shared_store_i32_indexed(s_idx, i, kb.load_i32(ptr_at(c, p[0], c.b.build_add(c0, i), 4)));
            });
            kb.sync();
            body(c0, n);
        });
    };

    kb.for_range(tid, E, block, [&](Value* e) { kb.shared_store_i32_indexed(s_cnt, e, c.i32(0)); });
    chunks([&](Value*, Value* n) {
        kb.for_range(tid, E, block, [&](Value* e) {
            Value* k = kb.for_range_reduce(c.i32(0), n, c.i32(1), kb.shared_load_i32_indexed(s_cnt, e),
                                           [&](Value* i, Value* cur) {
                Value* hit = c.b.build_eq(kb.shared_load_i32_indexed(s_idx, i), e);
                return c.b.build_add(cur, c.b.build_select(hit, c.i32(1), c.i32(0)));
            });
            kb.shared_store_i32_indexed(s_cnt, e, k);
        });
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
    // the slots: s_off[e] advances past each pair placed, ending at the
    // expert's end, so the tile pass takes the start back off it
    chunks([&](Value* c0, Value* n) {
        kb.for_range(tid, E, block, [&](Value* e) {
            Value* s1 = kb.for_range_reduce(c.i32(0), n, c.i32(1), kb.shared_load_i32_indexed(s_off, e),
                                            [&](Value* i, Value* s) {
                Value* hit = c.b.build_eq(kb.shared_load_i32_indexed(s_idx, i), e);
                kb.if_then(hit, [&] {
                    Value* q = c.b.build_add(c0, i);
                    kb.store_i32(ptr_at(c, p[1], s, 4), c.b.build_udiv(q, xdiv));
                    kb.store_i32(ptr_at(c, p[2], q, 4), s);
                });
                return c.b.build_add(s, c.b.build_select(hit, c.i32(1), c.i32(0)));
            });
            kb.shared_store_i32_indexed(s_off, e, s1);
        });
    });
    kb.sync();
    kb.for_range(tid, E, block, [&](Value* e) {
        Value* n = kb.shared_load_i32_indexed(s_cnt, e);
        Value* off = c.b.build_sub(kb.shared_load_i32_indexed(s_off, e), n);
        Value* t0 = kb.shared_load_i32_indexed(s_toff, e);
        kb.for_range(c.i32(0), tiles_of(n), c.i32(1), [&](Value* j) {
            Value* t3 = c.b.build_mul(c.b.build_add(t0, j), c.i32(3));
            Value* first = c.b.build_add(off, c.b.build_mul(j, bm));
            Value* end = c.b.build_add(first, bm);
            Value* last = c.b.build_add(off, n);
            kb.store_i32(ptr_at(c, p[3], t3, 4), e);
            kb.store_i32(ptr_at(c, p[3], c.b.build_add(t3, c.i32(1)), 4), first);
            kb.store_i32(ptr_at(c, p[3], c.b.build_add(t3, c.i32(2)), 4),
                         c.b.build_select(c.b.build_slt(end, last), end, last));
        });
    });
    Value* used = kb.shared_load_i32_indexed(s_toff, E);
    kb.for_range(c.b.build_add(used, tid), max_tiles, block, [&](Value* t) {
        Value* t3 = c.b.build_mul(t, c.i32(3));
        for (int f = 0; f < 3; ++f) kb.store_i32(ptr_at(c, p[3], c.b.build_add(t3, c.i32(f)), 4), c.i32(0));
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
