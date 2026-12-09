#include "mir_conv_aux.h"

#include "mir_common.h"
#include "mir_math.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::kernels {

namespace {

// Accumulates `delta` into `base[idx]` for FP32, FP16, or BF16 using 64-bit addressing.
void accum_elem_dt_i64(Ctx& c, Dtype dt, Value* base, Value* idx64, Value* delta) {
    Value* p = c.b.build_add(base, c.b.build_shl(idx64, c.kb.const_i64(dt == Dtype::FP32 ? 2 : 1)));
    Value* prev = load_lanes(c, dt, 1, p)[0];
    store_lanes(c, dt, 1, p, {c.b.build_add(prev, delta)});
}

Function* build_splitk_fold(Module& mod, Dtype dt) {
    std::vector<Type> params = {Type::ptr(), Type::ptr(), Type::i32(), Type::i32()};
    Function* fn = mod.create_function("mir_conv2d_splitk_fold", Type::void_type(), params);
    brass::codegen::KernelBuilder kb(mod, fn);
    Ctx c(kb);
    auto p = entry_params(c, fn);
    // 0:part(f32) 1:dst(dt) | 2:n 3:S
    Value* idx = kb.global_tid_x();
    kb.if_then(c.b.build_slt(idx, p[2]), [&] {
        Value* n64 = c.b.build_zext_i64(p[2]);
        Value* idx64 = c.b.build_zext_i64(idx);
        Value* acc = kb.for_range_reduce(
            c.i32(0), p[3], c.i32(1), c.f32(0.0f),
            [&](Value* s, Value* cur) -> Value* {
                Value* off = c.b.build_add(c.b.build_mul(c.b.build_zext_i64(s), n64), idx64);
                Value* v = kb.load_f32(c.b.build_add(p[0], c.b.build_shl(off, kb.const_i64(2))));
                return c.b.build_add(cur, v);
            });
        accum_elem_dt_i64(c, dt, p[1], idx64, acc);
    });
    c.b.build_ret_void();
    return finalize_fn(fn);
}

}  // namespace

Function* build_conv_aux_mir(Module& mod, std::uint32_t op, Dtype dt, std::uint8_t flags) {
    switch (op) {
        case 7u: return build_splitk_fold(mod, dt);
        default: throw std::runtime_error("build_conv_aux_mir: unknown op");
    }
}

}  // namespace brotensor::kernels
