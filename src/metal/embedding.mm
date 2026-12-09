// Metal embedding lookup forward via MirKind::Remap gather_rows. The backward
// and scatter_rows_add are shared in src/gpu/ops_loss.cpp.

#include "mtl_mir_cache.h"

#include <brotensor/runtime.h>

#import "internal.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace brotensor::detail::metal {

// Defined in resample.mm (MirKind::Remap RM_GATHER_ROWS).
void gather_rows(const Tensor& X, const Tensor& Idx, Tensor& Y);

namespace {

[[noreturn]] void fail(const char* op, const std::string& why) {
    throw std::runtime_error(std::string("brotensor: ") + op + ": " + why);
}

}  // namespace

void embedding_lookup_forward(const Tensor& table, const int32_t* d_idx, int B, Tensor& out) {
    constexpr const char* op = "embedding_lookup_forward";
    if (table.dtype != Dtype::FP32 && table.dtype != Dtype::FP16 && table.dtype != Dtype::BF16) {
        fail(op, "table must be FP32, FP16 or BF16");
    }
    if (B < 0) fail(op, "B must be >= 0");
    if (out.rows != B || out.cols != table.cols || out.dtype != table.dtype) {
        out.resize(B, table.cols, table.dtype);
    }
    if (B == 0 || table.cols == 0) return;
    if (!d_idx) fail(op, "null index pointer");
    NSUInteger ofs = 0;
    metal_impl::pool_require(d_idx, ofs, op, "indices");
    const Tensor idx = Tensor::view(table.device, const_cast<int32_t*>(d_idx), B, 1, Dtype::INT32);
    metal::gather_rows(table, idx, out);
}

}  // namespace brotensor::detail::metal
