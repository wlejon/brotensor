#pragma once

#include "tensor.h"

#include <vector>

namespace brotensor {

// Pure-C++ multi-GPU P2P collectives (zero external NCCL dependency; uses
// CUDA peer-to-peer memcpy when enabled via brotensor::init(), falling back
// cleanly to host staging otherwise).

// Reduces matching gradient tensors from one or more worker replicas onto
// `master_tensors`, then multiplies each master tensor by `scale` (e.g.
// `1.0f / (1 + worker_tensors.size())` for synchronous DDP averaging).
void reduce_to_master_p2p(
    const std::vector<Tensor*>& master_tensors,
    const std::vector<std::vector<Tensor*>>& worker_tensors,
    float scale = 1.0f);

// Broadcasts matching weight tensors from `master_tensors` to every worker
// replica in `worker_tensors`, preserving each worker's target device.
void broadcast_from_master_p2p(
    const std::vector<Tensor*>& master_tensors,
    const std::vector<std::vector<Tensor*>>& worker_tensors);

// Full in-place P2P all-reduce across all replicas `replica_tensors[0..K-1]`,
// scaling the summed result by `scale`.
void all_reduce_sum_p2p(
    const std::vector<std::vector<Tensor*>>& replica_tensors,
    float scale = 1.0f);

}  // namespace brotensor
