#include "mir_conv_igemm_mma.h"

#include "mir_common.h"
#include "mir_conv_mma.h"

#include <array>
#include <cstdint>
#include <vector>

namespace brotensor::kernels {

namespace {

constexpr int kBk = 32;
constexpr int kStages = 2;

// Shared tiles are rows of 32 halves (64 bytes, four 16-byte chunks), the
// chunk XOR-swizzled by row so ldmatrix reads are conflict-free.
Value* swz_bytes(Ctx& c, Value* row, Value* chunk) {
    Value* row_off = c.b.build_shl(row, c.i32(6));
    Value* swz = c.b.build_and(c.b.build_ashr(row, c.i32(1)), c.i32(3));
    return c.b.build_or(row_off, c.b.build_shl(c.b.build_xor(chunk, swz), c.i32(4)));
}

Value* swz_chunk(Ctx& c, Value* row, Value* chunk) {
    Value* row_off = c.b.build_shl(row, c.i32(2));
    Value* swz = c.b.build_and(c.b.build_ashr(row, c.i32(1)), c.i32(3));
    return c.b.build_or(row_off, c.b.build_xor(chunk, swz));
}

Value* make_i32x4(Ctx& c, const std::vector<Value*>& w, std::size_t o) {
    Value* v = c.b.build_vzero(Type::i32x4());
    for (std::uint32_t j = 0; j < 4; ++j) v = c.b.build_vinsert_lane(v, w[o + j], j);
    return v;
}

}  // namespace

Function* build_conv2d_igemm_mma_mir(Module& mod, bool has_bias, bool aligned_k4, int cfg_id, bool gemm,
                                     bool split) {
    const Conv2dMmaCfg& cfg = kConv2dMmaCfgs[cfg_id == 0 ? 0 : 1];
    const int bm = static_cast<int>(cfg.bm);
    const int bn = static_cast<int>(cfg.bn);
    const int warps_n = static_cast<int>(cfg.warps_n);
    const int threads = static_cast<int>(cfg.threads);
    const int wm = bm / static_cast<int>(cfg.warps_m);
    const int wn = bn / warps_n;
    const int mt = wm / 16;
    const int nt = wn / 8;
    const int num_accs = mt * nt;
    const int b_chunks = (bn * 4) / threads;
    const int a_stage_bytes = bm * kBk * 2;
    const int b_stage_bytes = bn * kBk * 2;
    const int a_stage_chunks = bm * 4;
    const int b_stage_chunks = bn * 4;
    const int sB_chunk_base = kStages * a_stage_chunks;
    // split: a second copy of both tiles, after the first, holds the lo halves.
    const int lo_chunk_base = kStages * (a_stage_chunks + b_stage_chunks);
    const int lo_byte_base = lo_chunk_base * 16;
    const int words_per_set = 8 + 4 * b_chunks;

    std::vector<Type> params(5, Type::ptr());
    params.insert(params.end(), 20, Type::i32());
    Function* fn = mod.create_function(split ? "mir_conv2d_igemm_mma_x3" : "mir_conv2d_igemm_mma",
                                       Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    Value* X = p[0];
    Value* Wt = p[1];
    Value* bias = p[2];
    Value* Cin = p[5];
    Value* H = p[6];
    Value* W = p[7];
    Value* Cout = p[8];
    Value* kH = p[9];
    Value* kW = p[10];
    Value* sh = p[11];
    Value* sw = p[12];
    Value* ph = p[13];
    Value* pw = p[14];
    Value* dh = p[15];
    Value* dw = p[16];
    Value* Wo = p[18];
    Value* M = p[19];
    Value* Ktot = p[20];
    Value* KHW = p[21];
    Value* HWo = p[22];

    // Split-K: block z sums K in [z kz, min(K, (z+1) kz)).
    Value* kz_id = kb.ctaid_z();
    Value* split0 = c.b.build_eq(kz_id, c.i32(0));
    Value* k_begin = c.b.build_mul(kz_id, p[23]);
    Value* k_end = smin_i32(c, c.b.build_add(k_begin, p[23]), Ktot);
    Value* part_off = c.b.build_mul(
        c.b.build_zext_i64(c.b.build_select(split0, c.i32(0), c.b.build_sub(kz_id, c.i32(1)))),
        c.b.build_zext_i64(p[24]));
    Value* Y = c.b.build_select(split0, p[3], c.b.build_add(p[4], c.b.build_shl(part_off, kb.const_i64(2))));
    Value* KT = c.b.build_lshr(c.b.build_add(c.b.build_sub(k_end, k_begin), c.i32(kBk - 1)), c.i32(5));

    Value* smem = kb.shared_alloc_u16(static_cast<std::uint32_t>(kStages * (bm + bn) * kBk * (split ? 2 : 1)));
    Value* sA_base = c.b.build_trunc_i32(smem);
    Value* sB_base = c.b.build_add(sA_base, c.i32(kStages * a_stage_bytes));

    Value* tid = kb.tid_x();
    Value* lane = c.b.build_and(tid, c.i32(31));
    Value* warp = c.b.build_lshr(tid, c.i32(5));
    Value* w_m = c.b.build_udiv(warp, c.i32(warps_n));
    Value* w_n = c.b.build_umod(warp, c.i32(warps_n));
    Value* m0 = c.b.build_mul(kb.ctaid_x(), c.i32(bm));
    Value* n0 = c.b.build_mul(kb.ctaid_y(), c.i32(bn));

    Value* hw_in = c.b.build_mul(H, W);
    Value* chw_in = c.b.build_mul(Cin, hw_in);

    // A loader: a warp owns k chunk a_ch (8 consecutive k, warp-uniform) of
    // 32 consecutive pixels a row pass, so a load reads 32 adjacent pixels.
    // Per pixel, fixed for the whole K loop: the image base plus the
    // window's top-left offset, and the window's (ih0, iw0); a pixel past M
    // gets ih0 = -2^30, which no tap brings into [0, H).
    Value* a_ch = c.b.build_and(warp, c.i32(3));
    Value* a_base_row = (cfg_id == 0)
        ? lane
        : c.b.build_add(c.b.build_shl(c.b.build_lshr(warp, c.i32(2)), c.i32(6)), lane);
    std::array<Value*, 2> a_chunk_off{}, pix_base{}, pix_ih0{}, pix_iw0{};
    for (int r = 0; r < 2; ++r) {
        Value* row = (r == 0) ? a_base_row : c.b.build_add(a_base_row, c.i32(32));
        Value* m_g = c.b.build_add(m0, row);
        Value* m_ok = c.b.build_slt(m_g, M);
        Value* safe_m = c.b.build_select(m_ok, m_g, c.i32(0));
        Value* n_img = c.b.build_udiv(safe_m, HWo);
        Value* rem = c.b.build_umod(safe_m, HWo);
        Value* oh = c.b.build_udiv(rem, Wo);
        Value* ow = c.b.build_umod(rem, Wo);
        Value* ih0 = c.b.build_sub(c.b.build_mul(oh, sh), ph);
        Value* iw0 = c.b.build_sub(c.b.build_mul(ow, sw), pw);
        const auto ru = static_cast<std::size_t>(r);
        a_chunk_off[ru] = swz_chunk(c, row, a_ch);
        pix_ih0[ru] = c.b.build_select(m_ok, ih0, c.i32(-(1 << 30)));
        pix_iw0[ru] = iw0;
        pix_base[ru] = c.b.build_add(c.b.build_mul(n_img, chw_in),
                                     c.b.build_add(c.b.build_mul(ih0, W), iw0));
    }

    // Row-major chunk loader (Wt, and X in GEMM mode): chunk i is row r0 +
    // row of a K-contiguous matrix, 8 consecutive k at ch * 8, so 4 threads
    // read a row's 128 bytes.
    struct RowChunks {
        std::vector<Value*> smem_chunk, row_ptr, row_ok, k_lane;
    };
    auto row_chunks = [&](int chunks, Value* base, Value* r0, Value* rows, int chunk_base) {
        RowChunks rc;
        for (int i = 0; i < chunks; ++i) {
            Value* lin = (i == 0) ? tid : c.b.build_add(tid, c.i32(i * threads));
            Value* row = c.b.build_lshr(lin, c.i32(2));
            Value* ch = c.b.build_and(lin, c.i32(3));
            rc.smem_chunk.push_back(c.b.build_add(c.i32(chunk_base), swz_chunk(c, row, ch)));
            Value* g_row = c.b.build_add(r0, row);
            Value* ok = c.b.build_slt(g_row, rows);
            Value* safe = c.b.build_select(ok, g_row, c.i32(0));
            rc.row_ok.push_back(ok);
            rc.row_ptr.push_back(c.b.build_add(
                base, c.b.build_shl(c.b.build_mul(c.b.build_zext_i64(safe), c.b.build_zext_i64(Ktot)),
                                    kb.const_i64(2))));
            rc.k_lane.push_back(c.b.build_shl(ch, c.i32(3)));
        }
        return rc;
    };
    const RowChunks bw_rows = row_chunks(b_chunks, Wt, n0, Cout, sB_chunk_base);
    const int a_chunks = (bm * 4) / threads;
    const RowChunks ax_rows = gemm ? row_chunks(a_chunks, X, m0, M, 0) : RowChunks{};

    // ldmatrix lane addresses (kk = 0; kk = 1 is addr ^ 32).
    Value* a_lane_row = c.b.build_and(lane, c.i32(15));
    Value* a_lane_ch = c.b.build_lshr(lane, c.i32(4));
    Value* wm_base = c.b.build_mul(w_m, c.i32(wm));
    std::vector<Value*> a_ld_off(static_cast<std::size_t>(mt));
    for (int i = 0; i < mt; ++i) {
        Value* row = c.b.build_add(c.b.build_add(wm_base, c.i32(i * 16)), a_lane_row);
        a_ld_off[static_cast<std::size_t>(i)] = c.b.build_add(sA_base, swz_bytes(c, row, a_lane_ch));
    }
    Value* mi = c.b.build_lshr(lane, c.i32(3));
    Value* b_lane_row = c.b.build_add(c.b.build_shl(c.b.build_lshr(mi, c.i32(1)), c.i32(3)),
                                      c.b.build_and(lane, c.i32(7)));
    Value* b_lane_ch = c.b.build_and(mi, c.i32(1));
    Value* wn_base = c.b.build_mul(w_n, c.i32(wn));
    std::vector<Value*> b_ld_off(static_cast<std::size_t>(nt / 2));
    for (int j = 0; j < nt / 2; ++j) {
        Value* row = c.b.build_add(c.b.build_add(wn_base, c.i32(j * 16)), b_lane_row);
        b_ld_off[static_cast<std::size_t>(j)] = c.b.build_add(sB_base, swz_bytes(c, row, b_lane_ch));
    }

    // Pack 8 FP32 into the tile words: 4 FP16 pairs, or (split) 4 BF16 hi
    // pairs then 4 BF16 lo pairs, x = hi + lo to ~17 bits.
    auto pack8 = [&](const std::array<Value*, 8>& v) -> std::vector<Value*> {
        std::vector<Value*> out;
        if (!split) {
            for (int pr = 0; pr < 4; ++pr) out.push_back(kb.pack_f16x2(v[2 * pr], v[2 * pr + 1]));
            return out;
        }
        std::array<Value*, 8> hb{}, lb{};
        for (std::size_t e = 0; e < 8; ++e) {
            hb[e] = kb.f32_to_bf16(v[e]);
            lb[e] = kb.f32_to_bf16(c.b.build_sub(v[e], kb.bf16_to_f32(hb[e])));
        }
        auto pair = [&](Value* lo16, Value* hi16) {
            return c.b.build_or(c.b.build_and(lo16, c.i32(0xffff)), c.b.build_shl(hi16, c.i32(16)));
        };
        for (std::size_t pr = 0; pr < 4; ++pr) out.push_back(pair(hb[2 * pr], hb[2 * pr + 1]));
        for (std::size_t pr = 0; pr < 4; ++pr) out.push_back(pair(lb[2 * pr], lb[2 * pr + 1]));
        return out;
    };
    const std::size_t chunk_words = split ? 8u : 4u;

    // One row chunk: 8 consecutive FP32 of a row, packed.
    auto load_row_chunk = [&](const RowChunks& rc, int i, Value* k0) -> std::vector<Value*> {
        const auto iu = static_cast<std::size_t>(i);
        Value* kb0 = c.b.build_add(k0, rc.k_lane[iu]);
        auto scalar = [&]() -> std::vector<Value*> {
            std::array<Value*, 8> v{};
            for (int e = 0; e < 8; ++e) {
                Value* kk = c.b.build_add(kb0, c.i32(e));
                Value* ok = c.b.build_and(rc.row_ok[iu], c.b.build_slt(kk, k_end));
                Value* skk = c.b.build_select(ok, kk, c.i32(0));
                v[static_cast<std::size_t>(e)] =
                    c.b.build_select(ok, kb.load_f32(ptr_at(c, rc.row_ptr[iu], skk, 4)), c.f32(0.0f));
            }
            return pack8(v);
        };
        if (!aligned_k4) return scalar();
        Value* full = c.b.build_and(rc.row_ok[iu], c.b.build_sle(c.b.build_add(kb0, c.i32(8)), k_end));
        return emit_if_else_values(
            c, full, std::vector<Type>(chunk_words, Type::i32()),
            [&]() -> std::vector<Value*> {
                Value* src = ptr_at(c, rc.row_ptr[iu], kb0, 4);
                Value* lo = kb.vload_f32x4(src);
                Value* hi = kb.vload_f32x4(src, 16);
                std::array<Value*, 8> v{};
                for (std::uint32_t e = 0; e < 4; ++e) {
                    v[e] = c.b.build_vextract_lane(lo, e);
                    v[4 + e] = c.b.build_vextract_lane(hi, e);
                }
                return pack8(v);
            },
            scalar);
    };

    // Fetch the next tile into registers: 2 x 4 packed words of A then
    // b_chunks x 4 words of B (words_per_set), and with split a second set,
    // the lo halves, after the first.
    auto fetch = [&](Value* kt) -> std::vector<Value*> {
        Value* k0 = c.b.build_add(k_begin, c.b.build_shl(kt, c.i32(5)));
        std::vector<Value*> hi_words, lo_words;
        auto add = [&](const std::vector<Value*>& w) {
            hi_words.insert(hi_words.end(), w.begin(), w.begin() + 4);
            if (split) lo_words.insert(lo_words.end(), w.begin() + 4, w.end());
        };
        auto finish = [&] {
            for (int i = 0; i < b_chunks; ++i) add(load_row_chunk(bw_rows, i, k0));
            hi_words.insert(hi_words.end(), lo_words.begin(), lo_words.end());
            return hi_words;
        };
        if (gemm) {
            for (int i = 0; i < a_chunks; ++i) add(load_row_chunk(ax_rows, i, k0));
            return finish();
        }

        // The thread's 8 k decode once (two divisions), then step (ic, kh, kw).
        Value* gk = c.b.build_add(k0, c.b.build_shl(a_ch, c.i32(3)));
        Value* sk = c.b.build_select(c.b.build_slt(gk, k_end), gk, c.i32(0));
        Value* ic = c.b.build_udiv(sk, KHW);
        Value* rem = c.b.build_umod(sk, KHW);
        Value* kh = c.b.build_udiv(rem, kW);
        Value* kw = c.b.build_umod(rem, kW);
        std::array<Value*, 8> k_ok{}, dkh{}, dkw{}, koff{};
        for (int q = 0; q < 8; ++q) {
            const auto qu = static_cast<std::size_t>(q);
            if (q > 0) {
                Value* kw1 = c.b.build_add(kw, c.i32(1));
                Value* wrap_w = c.b.build_eq(kw1, kW);
                kw = c.b.build_select(wrap_w, c.i32(0), kw1);
                Value* kh1 = c.b.build_select(wrap_w, c.b.build_add(kh, c.i32(1)), kh);
                Value* wrap_h = c.b.build_eq(kh1, kH);
                kh = c.b.build_select(wrap_h, c.i32(0), kh1);
                ic = c.b.build_select(wrap_h, c.b.build_add(ic, c.i32(1)), ic);
            }
            k_ok[qu] = c.b.build_slt(c.b.build_add(gk, c.i32(q)), k_end);
            dkh[qu] = c.b.build_mul(kh, dh);
            dkw[qu] = c.b.build_mul(kw, dw);
            koff[qu] = c.b.build_add(c.b.build_mul(ic, hw_in),
                                     c.b.build_add(c.b.build_mul(dkh[qu], W), dkw[qu]));
        }
        for (int r = 0; r < 2; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            std::array<Value*, 8> v{};
            for (int q = 0; q < 8; ++q) {
                const auto qu = static_cast<std::size_t>(q);
                // Unsigned compares fold ih >= 0 into ih < H.
                Value* ih = c.b.build_add(pix_ih0[ru], dkh[qu]);
                Value* iw = c.b.build_add(pix_iw0[ru], dkw[qu]);
                Value* ok = c.b.build_and(k_ok[qu], c.b.build_and(c.b.build_ult(ih, H), c.b.build_ult(iw, W)));
                Value* off = c.b.build_select(ok, c.b.build_add(pix_base[ru], koff[qu]), c.i32(0));
                Value* x = kb.load_f32(c.b.build_add(X, c.b.build_shl(c.b.build_zext_i64(off), kb.const_i64(2))));
                v[qu] = c.b.build_select(ok, x, c.f32(0.0f));
            }
            add(pack8(v));
        }
        return finish();
    };

    auto store = [&](Value* st, const std::vector<Value*>& words) {
        for (int set = 0; set < (split ? 2 : 1); ++set) {
            const std::size_t w0 = static_cast<std::size_t>(set * words_per_set);
            Value* base = c.i32(set * lo_chunk_base);
            Value* a_off = c.b.build_add(base, c.b.build_mul(st, c.i32(a_stage_chunks)));
            for (int r = 0; r < 2; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                Value* chunk = gemm ? ax_rows.smem_chunk[ru] : a_chunk_off[ru];
                kb.shared_store_i32x4_indexed(smem, c.b.build_add(chunk, a_off),
                                              make_i32x4(c, words, w0 + 4 * ru));
            }
            Value* b_off = c.b.build_add(base, c.b.build_mul(st, c.i32(b_stage_chunks)));
            for (int i = 0; i < b_chunks; ++i) {
                kb.shared_store_i32x4_indexed(
                    smem, c.b.build_add(bw_rows.smem_chunk[static_cast<std::size_t>(i)], b_off),
                    make_i32x4(c, words, w0 + static_cast<std::size_t>(8 + 4 * i)));
            }
        }
    };

    // split: acc += A_hi B_hi + A_hi B_lo + A_lo B_hi (the lo lo term is
    // below the sum's rounding), all BF16 products into FP32.
    const char* mma_sym = split ? "ptx_mma_m16n8k16_bf16_f32" : "ptx_mma_m16n8k16_f16_f32";
    auto emit_mma = [&](Value* st, std::vector<Value*>& accs) {
        Value* a_st_off = c.b.build_mul(st, c.i32(a_stage_bytes));
        Value* b_st_off = c.b.build_mul(st, c.i32(b_stage_bytes));
        for (int kk = 0; kk < 2; ++kk) {
            auto a_addr = [&](int i, int set) -> Value* {
                Value* p0 = c.b.build_add(a_ld_off[static_cast<std::size_t>(i)], a_st_off);
                if (set) p0 = c.b.build_add(p0, c.i32(lo_byte_base));
                return (kk == 0) ? p0 : c.b.build_xor(p0, c.i32(32));
            };
            auto b_addr = [&](int j, int set) -> Value* {
                Value* p0 = c.b.build_add(b_ld_off[static_cast<std::size_t>(j)], b_st_off);
                if (set) p0 = c.b.build_add(p0, c.i32(lo_byte_base));
                return (kk == 0) ? p0 : c.b.build_xor(p0, c.i32(32));
            };
            auto load_b = [&](int set, std::vector<Value*>& b0, std::vector<Value*>& b1) {
                b0.assign(static_cast<std::size_t>(nt), nullptr);
                b1.assign(static_cast<std::size_t>(nt), nullptr);
                for (int j = 0; j < nt / 2; ++j) {
                    Value* r = c.b.build_call("ptx_ldmatrix_x4", Type::i32x4(), {b_addr(j, set)});
                    const auto j2 = static_cast<std::size_t>(2 * j);
                    b0[j2] = c.b.build_vextract_lane(r, 0);
                    b1[j2] = c.b.build_vextract_lane(r, 1);
                    b0[j2 + 1u] = c.b.build_vextract_lane(r, 2);
                    b1[j2 + 1u] = c.b.build_vextract_lane(r, 3);
                }
            };
            std::vector<Value*> bh0, bh1, bl0, bl1;
            load_b(0, bh0, bh1);
            if (split) load_b(1, bl0, bl1);
            for (int i = 0; i < mt; ++i) {
                Value* ah = c.b.build_call("ptx_ldmatrix_x4", Type::i32x4(), {a_addr(i, 0)});
                Value* al = split ? c.b.build_call("ptx_ldmatrix_x4", Type::i32x4(), {a_addr(i, 1)}) : nullptr;
                for (int j = 0; j < nt; ++j) {
                    const auto idx = static_cast<std::size_t>(i * nt + j);
                    const auto ju = static_cast<std::size_t>(j);
                    Value* acc = accs[idx];
                    if (split) {
                        acc = c.b.build_call(mma_sym, Type::f32x4(), {al, bh0[ju], bh1[ju], acc});
                        acc = c.b.build_call(mma_sym, Type::f32x4(), {ah, bl0[ju], bl1[ju], acc});
                    }
                    accs[idx] = c.b.build_call(mma_sym, Type::f32x4(), {ah, bh0[ju], bh1[ju], acc});
                }
            }
        }
    };

    kb.if_then(c.b.build_slt(c.i32(0), KT), [&] {
        store(c.i32(0), fetch(c.i32(0)));
        kb.sync();
    });

    std::vector<Value*> init;
    init.reserve(static_cast<std::size_t>(num_accs + 1));
    for (int i = 0; i < num_accs; ++i) init.push_back(c.b.build_vzero(Type::f32x4()));
    init.push_back(c.i32(0));
    std::vector<Value*> state = kb.for_range_reduce_n(
        c.i32(0), c.b.build_sub(KT, c.i32(1)), c.i32(1), init,
        [&](Value* kt, const std::vector<Value*>& cur) -> std::vector<Value*> {
            std::vector<Value*> accs(cur.begin(), cur.begin() + num_accs);
            Value* st = cur.back();
            Value* nxt = c.b.build_xor(st, c.i32(1));
            auto words = fetch(c.b.build_add(kt, c.i32(1)));
            emit_mma(st, accs);
            store(nxt, words);
            kb.sync();
            accs.push_back(nxt);
            return accs;
        });

    std::vector<Value*> loop_accs(state.begin(), state.begin() + num_accs);
    Value* tail_st = state.back();
    std::vector<Value*> accs = emit_if_else_values(
        c, c.b.build_sgt(KT, c.i32(0)), std::vector<Type>(static_cast<std::size_t>(num_accs), Type::f32x4()),
        [&]() -> std::vector<Value*> {
            std::vector<Value*> a = loop_accs;
            emit_mma(tail_st, a);
            return a;
        },
        [&]() -> std::vector<Value*> { return loop_accs; });

    // Epilogue: Y[n, oc, sp] (+ bias[oc] on split 0).
    Value* g = c.b.build_lshr(lane, c.i32(2));
    Value* t2 = c.b.build_shl(c.b.build_and(lane, c.i32(3)), c.i32(1));
    Value* cout_hwo = c.b.build_mul(c.b.build_zext_i64(Cout), c.b.build_zext_i64(HWo));
    Value* hwo64 = c.b.build_zext_i64(HWo);
    for (int j = 0; j < nt; ++j) {
        for (int c_off = 0; c_off < 2; ++c_off) {
            Value* oc = c.b.build_add(c.b.build_add(n0, wn_base), c.b.build_add(c.i32(j * 8 + c_off), t2));
            kb.if_then(c.b.build_slt(oc, Cout), [&] {
                Value* bv = has_bias
                    ? c.b.build_select(split0, kb.load_f32(ptr_at(c, bias, oc, 4)), c.f32(0.0f))
                    : nullptr;
                Value* oc_off = c.b.build_mul(c.b.build_zext_i64(oc), hwo64);
                for (int i = 0; i < mt; ++i) {
                    Value* frag = accs[static_cast<std::size_t>(i * nt + j)];
                    for (int h = 0; h < 2; ++h) {
                        Value* m_g = c.b.build_add(c.b.build_add(m0, wm_base),
                                                   c.b.build_add(c.i32(i * 16 + h * 8), g));
                        kb.if_then(c.b.build_slt(m_g, M), [&] {
                            Value* n_b = c.b.build_udiv(m_g, HWo);
                            Value* sp = c.b.build_umod(m_g, HWo);
                            Value* idx = c.b.build_add(
                                c.b.build_add(c.b.build_mul(c.b.build_zext_i64(n_b), cout_hwo), oc_off),
                                c.b.build_zext_i64(sp));
                            Value* v = c.b.build_vextract_lane(frag, static_cast<std::uint32_t>(2 * h + c_off));
                            if (bv) v = c.b.build_add(v, bv);
                            kb.store_f32(c.b.build_add(Y, c.b.build_shl(idx, kb.const_i64(2))), v);
                        });
                    }
                }
            });
        }
    }

    c.b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

}  // namespace brotensor::kernels
