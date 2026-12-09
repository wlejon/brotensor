#pragma once

// The ops written once for every GPU backend over gpu::launch (launch.h).
// A backend registers its launcher and then calls fill_vtable, which installs
// these ops in the slots its own fill functions left null (a backend-specific
// tuned path, registered first, keeps its slot). No kernel or brass headers
// here: Objective-C++ backend files include it.

#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

namespace brotensor::gpu {

void fill_vtable(detail::OpsVTable& v);

// Sets an op-table slot unless the backend already has.
template <typename Fn>
inline void fill(Fn& slot, Fn fn) {
    if (!slot) slot = fn;
}

// The families fill_vtable installs.
void fill_vtable_norm(detail::OpsVTable& v);

// out (X.cols elements of X's dtype) += the column sums of X, FP32
// accumulation: the bias gradients of the linear ops.
void column_sum_accumulate(const Tensor& X, Tensor& out);

}  // namespace brotensor::gpu
