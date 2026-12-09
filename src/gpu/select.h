#pragma once

// The top-k / long-row selection kernels on a GPU device, for kernels::plan_*.

#include "../kernels/select_plan.h"

#include <brotensor/tensor.h>

namespace brotensor::gpu {

kernels::TopkDispatch topk_dispatch(Device dev);

}  // namespace brotensor::gpu
