#include "mir_conv_igemm_f32.h"

#include "mir_common.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::kernels {

namespace {

constexpr int kBm = 128;
constexpr int kBn = 64;
constexpr int kBnp = kBn + 4;  // padded W row
constexpr int kBk = 16;
constexpr int kAPix = 8;       // A-tile pixels a thread loads
constexpr int kAcc = 32;       // 8 pixels x 4 channels a thread

using jit::gpu_mir::bits_to_f32;

Value* make_f32x4(Ctx& c, Value* v0, Value* v1, Value* v2, Value* v3) {
    Value* v = c.b.build_vzero(Type::f32x4());
    v = c.b.build_vinsert_lane(v, v0, 0);
    v = c.b.build_vinsert_lane(v, v1, 1);
    v = c.b.build_vinsert_lane(v, v2, 2);
    return c.b.build_vinsert_lane(v, v3, 3);
}

}  // namespace

Function* build_conv2d_igemm_f32_mir(Module& mod, bool has_bias, bool vec_store, bool idx32) {
    std::vector<Type> params(5, Type::ptr());
    params.insert(params.end(), 20, Type::i32());
    const std::string name = std::string("mir_conv2d_igemm_f32") + (idx32 ? "_i32" : "");
    Function* fn = mod.create_function(name, Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // 0:X 1:Wt 2:bias 3:Y 4:part
    // 5:Cin 6:H 7:W 8:Cout 9:kH 10:kW 11:sh 12:sw 13:ph 14:pw 15:dh 16:dw 17:Ho 18:Wo 19:M 20:K 21:KHW
    // 22:HWo 23:kz (K a split, a multiple of 16) 24:n (N Cout HWo)
    Value* X = p[0];
    Value* Wt = p[1];
    Value* bias = p[2];
    Value* Cin = p[5];
    Value* H = p[6];
    Value* W = p[7];
    Value* Cout = p[8];
    Value* kW = p[10];
    Value* sh = p[11];
    Value* sw = p[12];
    Value* ph = p[13];
    Value* pw = p[14];
    Value* dh = p[15];
    Value* dw = p[16];
    Value* Wo = p[18];
    Value* M = p[19];
    Value* KHW = p[21];
    Value* HWo = p[22];

    // Split-K: block z sums K in [z kz, min(K, (z+1) kz)). Split 0 writes Y
    // with the bias; split z > 0 writes part + (z-1) n, which a fold adds in.
    Value* kz_id = kb.ctaid_z();
    Value* split0 = c.b.build_eq(kz_id, c.i32(0));
    Value* k_begin = c.b.build_mul(kz_id, p[23]);
    Value* K = c.b.build_select(c.b.build_slt(c.b.build_add(k_begin, p[23]), p[20]),
                                c.b.build_add(k_begin, p[23]), p[20]);  // this split's K end
    Value* part_off = c.b.build_mul(c.b.build_zext_i64(c.b.build_select(split0, c.i32(0), c.b.build_sub(kz_id, c.i32(1)))),
                                    c.b.build_zext_i64(p[24]));
    Value* Y = c.b.build_select(split0, p[3], c.b.build_add(p[4], c.b.build_shl(part_off, kb.const_i64(2))));

    Value* As = kb.shared_alloc_f32(2u * kBk * kBm);                                   // [2][16][128]
    Value* Bs = kb.shared_alloc_f32(2u * kBk * kBnp);  // [2][16][68]

    Value* tid = kb.tid_x();
    Value* m0 = c.b.build_mul(kb.ctaid_x(), c.i32(kBm));
    Value* n0 = c.b.build_mul(kb.ctaid_y(), c.i32(kBn));

    // A loader: each thread owns one K row (a_k) of the tile and 8 pixels
    // a_m + 16 q, so a load instruction reads 16 consecutive pixels a row
    // and the K index decodes once a tile, not once an element. Per pixel,
    // fixed for the whole K loop: the image's base offset and the window's
    // top-left (ih0, iw0); a pixel past M gets ih0 = -2^30, which no tap
    // brings into [0, H). idx32: X has < 2^31 elements, offsets stay 32-bit.
    Value* a_m = c.b.build_and(tid, c.i32(15));
    Value* a_k = c.b.build_lshr(tid, c.i32(4));
    Value* hw_in = c.b.build_mul(H, W);
    Value* chw_in = c.b.build_mul(Cin, hw_in);
    std::array<Value*, kAPix> pix_base{}, pix_ih0{}, pix_iw0{};
    for (int q = 0; q < kAPix; ++q) {
        Value* m_glob = c.b.build_add(m0, c.b.build_add(a_m, c.i32(16 * q)));
        Value* m_ok = c.b.build_slt(m_glob, M);
        Value* safe_m = c.b.build_select(m_ok, m_glob, c.i32(0));
        Value* n_img = c.b.build_udiv(safe_m, HWo);
        Value* rem_p = c.b.build_umod(safe_m, HWo);
        Value* oh = c.b.build_udiv(rem_p, Wo);
        Value* ow = c.b.build_umod(rem_p, Wo);
        Value* ih0 = c.b.build_sub(c.b.build_mul(oh, sh), ph);
        Value* iw0 = c.b.build_sub(c.b.build_mul(ow, sw), pw);
        pix_ih0[q] = c.b.build_select(m_ok, ih0, c.i32(-(1 << 30)));
        pix_iw0[q] = iw0;
        // n chw + ih0 W + iw0, signed (the window may start in the padding).
        Value* win = c.b.build_add(c.b.build_mul(ih0, W), iw0);
        pix_base[q] = idx32 ? c.b.build_add(c.b.build_mul(n_img, chw_in), win)
                            : c.b.build_add(c.b.build_mul(c.b.build_zext_i64(n_img), c.b.build_zext_i64(chw_in)),
                                            c.b.build_sext_i64(win));
    }

    // W loader: each thread owns output channel b_n and 4 consecutive K (b_k + 0..3).
    Value* b_n = c.b.build_lshr(tid, c.i32(2));
    Value* b_k = c.b.build_shl(c.b.build_and(tid, c.i32(3)), c.i32(2));
    Value* bn_glob = c.b.build_add(n0, b_n);
    Value* n_ok = c.b.build_slt(bn_glob, Cout);
    Value* safe_bn = c.b.build_select(n_ok, bn_glob, c.i32(0));
    Value* wrow = c.b.build_add(
        Wt, c.b.build_shl(c.b.build_mul(c.b.build_zext_i64(safe_bn), c.b.build_zext_i64(p[20])), kb.const_i64(2)));

    auto load_tiles = [&](Value* k0) -> std::vector<Value*> {
        std::vector<Value*> regs(kAPix + 4);
        Value* k = c.b.build_add(k0, a_k);
        Value* k_ok = c.b.build_slt(k, K);
        Value* sk = c.b.build_select(k_ok, k, c.i32(0));
        Value* ic = c.b.build_udiv(sk, KHW);
        Value* r = c.b.build_umod(sk, KHW);
        Value* kh = c.b.build_udiv(r, kW);
        Value* kw = c.b.build_umod(r, kW);
        Value* dkh = c.b.build_mul(kh, dh);
        Value* dkw = c.b.build_mul(kw, dw);
        // ic H W + dkh W + dkw: the tap's offset from a window's top-left.
        Value* tap = c.b.build_add(c.b.build_mul(dkh, W), dkw);
        Value* koff = idx32 ? c.b.build_add(c.b.build_mul(ic, hw_in), tap)
                            : c.b.build_add(c.b.build_mul(c.b.build_zext_i64(ic), c.b.build_zext_i64(hw_in)),
                                            c.b.build_sext_i64(tap));
        for (int q = 0; q < kAPix; ++q) {
            // Unsigned compares fold ih >= 0 into ih < H.
            Value* ih = c.b.build_add(pix_ih0[q], dkh);
            Value* iw = c.b.build_add(pix_iw0[q], dkw);
            Value* in_ok = c.b.build_and(k_ok, c.b.build_and(c.b.build_ult(ih, H), c.b.build_ult(iw, W)));
            Value* off = c.b.build_add(pix_base[q], koff);
            Value* idx = idx32 ? c.b.build_zext_i64(c.b.build_select(in_ok, off, c.i32(0)))
                               : c.b.build_select(in_ok, off, kb.const_i64(0));
            Value* loaded = kb.load_f32(c.b.build_add(X, c.b.build_shl(idx, kb.const_i64(2))));
            regs[static_cast<std::size_t>(q)] = c.b.build_select(in_ok, loaded, c.f32(0.0f));
        }
        for (int e = 0; e < 4; ++e) {
            Value* kk = c.b.build_add(k0, c.b.build_add(b_k, c.i32(e)));
            Value* ok = c.b.build_and(n_ok, c.b.build_slt(kk, K));
            Value* skk = c.b.build_select(ok, kk, c.i32(0));
            regs[static_cast<std::size_t>(kAPix + e)] =
                c.b.build_select(ok, kb.load_f32(ptr_at(c, wrow, skk, 4)), c.f32(0.0f));
        }
        return regs;
    };

    auto store_tiles = [&](Value* buf, const std::vector<Value*>& regs) {
        Value* a_buf = c.b.build_mul(buf, c.i32(kBk * kBm));
        Value* b_buf = c.b.build_mul(buf, c.i32(kBk * kBnp));
        Value* a_row = c.b.build_add(a_buf, c.b.build_add(c.b.build_mul(a_k, c.i32(kBm)), a_m));
        for (int q = 0; q < kAPix; ++q) {
            kb.shared_store_f32_indexed(As, c.b.build_add(a_row, c.i32(16 * q)), regs[static_cast<std::size_t>(q)]);
        }
        for (int e = 0; e < 4; ++e) {
            Value* k = c.b.build_add(b_k, c.i32(e));
            Value* sidx = c.b.build_add(b_buf, c.b.build_add(c.b.build_mul(k, c.i32(kBnp)), b_n));
            kb.shared_store_f32_indexed(Bs, sidx, regs[static_cast<std::size_t>(kAPix + e)]);
        }
    };

    // Prefill stage 0.
    store_tiles(c.i32(0), load_tiles(k_begin));
    kb.sync();

    // Compute: thread (tm, tn) holds pixels {tm*4 + 0..3, 64 + tm*4 + 0..3}
    // x channels tn*4 + 0..3; acc[i * 4 + j].
    Value* tm = c.b.build_and(tid, c.i32(15));
    Value* tn = c.b.build_lshr(tid, c.i32(4));
    auto acc_at = [](int i, int j) { return static_cast<std::size_t>(i * 4 + j); };

    auto emit_fma_tile = [&](Value* buf, std::vector<Value*>& accs) {
        Value* a_buf_v4 = c.b.build_mul(buf, c.i32(kBk * (kBm / 4)));
        Value* b_buf_v4 = c.b.build_mul(buf, c.i32(kBk * (kBnp / 4)));
        for (int k = 0; k < kBk; ++k) {
            Value* a0_v4 = kb.shared_load_i32x4_indexed(
                As, c.b.build_add(a_buf_v4, c.b.build_add(c.i32(k * (kBm / 4)), tm)));
            Value* a1_v4 = kb.shared_load_i32x4_indexed(
                As, c.b.build_add(a_buf_v4, c.b.build_add(c.i32(k * (kBm / 4) + 16), tm)));
            std::array<Value*, 8> av{};
            for (std::uint32_t u = 0; u < 4; ++u) {
                av[u] = bits_to_f32(c, c.b.build_vextract_lane(a0_v4, u));
                av[4u + u] = bits_to_f32(c, c.b.build_vextract_lane(a1_v4, u));
            }
            Value* b_v4 = kb.shared_load_i32x4_indexed(
                Bs, c.b.build_add(b_buf_v4, c.b.build_add(c.i32(k * (kBnp / 4)), tn)));
            std::array<Value*, 4> bv{};
            for (std::uint32_t u = 0; u < 4; ++u) bv[u] = bits_to_f32(c, c.b.build_vextract_lane(b_v4, u));
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 4; ++j) {
                    accs[acc_at(i, j)] = c.b.build_fma_f32(av[static_cast<std::size_t>(i)],
                                                            bv[static_cast<std::size_t>(j)], accs[acc_at(i, j)]);
                }
            }
        }
    };

    std::vector<Value*> init(kAcc + 1, c.f32(0.0f));
    init[kAcc] = c.i32(0);  // buf

    Value* k_limit = c.b.build_sub(K, c.i32(kBk));
    std::vector<Value*> state = kb.for_range_reduce_n(
        k_begin, k_limit, c.i32(kBk), init,
        [&](Value* k0, const std::vector<Value*>& cur) -> std::vector<Value*> {
            std::vector<Value*> cur_accs(cur.begin(), cur.begin() + kAcc);
            Value* buf = cur[kAcc];
            Value* nxt_buf = c.b.build_xor(buf, c.i32(1));
            auto nxt_regs = load_tiles(c.b.build_add(k0, c.i32(kBk)));
            emit_fma_tile(buf, cur_accs);
            store_tiles(nxt_buf, nxt_regs);
            kb.sync();
            cur_accs.push_back(nxt_buf);
            return cur_accs;
        });

    std::vector<Value*> accs(state.begin(), state.begin() + kAcc);
    emit_fma_tile(state[kAcc], accs);

    // Epilogue scatter: Y[n, oc, sp] (+ bias[oc]).
    Value* cout_hwo = c.b.build_mul(c.b.build_zext_i64(Cout), c.b.build_zext_i64(HWo));
    Value* hwo64 = c.b.build_zext_i64(HWo);
    {
        for (int j = 0; j < 4; ++j) {
            Value* oc = c.b.build_add(n0, c.b.build_add(c.b.build_shl(tn, c.i32(2)), c.i32(j)));
            kb.if_then(c.b.build_slt(oc, Cout), [&] {
                Value* bv = has_bias ? c.b.build_select(split0, kb.load_f32(ptr_at(c, bias, oc, 4)), c.f32(0.0f))
                                     : c.f32(0.0f);
                Value* oc_off = c.b.build_mul(c.b.build_zext_i64(oc), hwo64);
                for (int hm = 0; hm < 2; ++hm) {
                    Value* mb = c.b.build_add(m0, c.b.build_add(c.i32(hm * 64), c.b.build_shl(tm, c.i32(2))));
                    auto acc_v = [&](int i) { return c.b.build_add(accs[acc_at(hm * 4 + i, j)], bv); };
                    kb.if_then(c.b.build_slt(mb, M), [&] {
                        auto emit_scalar = [&] {
                            for (int i = 0; i < 4; ++i) {
                                Value* m_i = c.b.build_add(mb, c.i32(i));
                                kb.if_then(c.b.build_slt(m_i, M), [&] {
                                    Value* ni = c.b.build_udiv(m_i, HWo);
                                    Value* pi = c.b.build_umod(m_i, HWo);
                                    Value* y_idx = c.b.build_add(
                                        c.b.build_add(c.b.build_mul(c.b.build_zext_i64(ni), cout_hwo), oc_off),
                                        c.b.build_zext_i64(pi));
                                    kb.store_f32(c.b.build_add(Y, c.b.build_shl(y_idx, kb.const_i64(2))), acc_v(i));
                                });
                            }
                        };
                        if (vec_store) {
                            emit_if_else_values(
                                c, c.b.build_slt(c.b.build_add(mb, c.i32(3)), M), {},
                                [&]() -> std::vector<Value*> {
                                    Value* n_b = c.b.build_udiv(mb, HWo);
                                    Value* p_b = c.b.build_umod(mb, HWo);
                                    Value* y_idx = c.b.build_add(
                                        c.b.build_add(c.b.build_mul(c.b.build_zext_i64(n_b), cout_hwo), oc_off),
                                        c.b.build_zext_i64(p_b));
                                    Value* v4 = make_f32x4(c, acc_v(0), acc_v(1), acc_v(2), acc_v(3));
                                    kb.vstore_f32x4(c.b.build_add(Y, c.b.build_shl(y_idx, kb.const_i64(2))), v4);
                                    return {};
                                },
                                [&]() -> std::vector<Value*> {
                                    emit_scalar();
                                    return {};
                                });
                        } else {
                            emit_scalar();
                        }
                    });
                }
            });
        }
    }

    c.b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

}  // namespace brotensor::kernels
