#include <brotensor/multi_gpu.h>
#include <brotensor/ops.h>
#include <brotensor/runtime.h>

#include <stdexcept>
#include <unordered_set>

namespace brotensor {

void reduce_to_master_p2p(
    const std::vector<Tensor*>& master_tensors,
    const std::vector<std::vector<Tensor*>>& worker_tensors,
    float scale) {
    if (master_tensors.empty() || worker_tensors.empty()) {
        if (scale != 1.0f) {
            for (Tensor* mt : master_tensors) {
                if (mt && !mt->empty()) {
                    DeviceScope ds(mt->device);
                    scale_inplace(*mt, scale);
                }
            }
        }
        return;
    }

    const size_t n = master_tensors.size();
    for (const auto& wg : worker_tensors) {
        if (wg.size() != n) {
            throw std::runtime_error("brotensor: reduce_to_master_p2p: replica tensor count mismatch");
        }
    }

    // Ensure every participating GPU has completed its backward stream before P2P reads.
    sync_all();

    for (size_t i = 0; i < n; ++i) {
        Tensor* dst = master_tensors[i];
        if (!dst || dst->empty()) continue;
        const Device master_dev = dst->device;
        DeviceScope scope(master_dev);
        for (const auto& wg : worker_tensors) {
            Tensor* src = wg[i];
            if (!src || src->empty()) continue;
            if (src->device == master_dev) {
                add_inplace(*dst, *src);
            } else {
                Tensor peer_copy = src->to(master_dev);
                add_inplace(*dst, peer_copy);
            }
        }
        if (scale != 1.0f) {
            scale_inplace(*dst, scale);
        }
    }
}

void broadcast_from_master_p2p(
    const std::vector<Tensor*>& master_tensors,
    const std::vector<std::vector<Tensor*>>& worker_tensors) {
    if (master_tensors.empty() || worker_tensors.empty()) return;

    const size_t n = master_tensors.size();
    for (const auto& ww : worker_tensors) {
        if (ww.size() != n) {
            throw std::runtime_error("brotensor: broadcast_from_master_p2p: replica tensor count mismatch");
        }
    }

    // Ensure master's optimizer step has finished writing updated weights before P2P reads.
    sync_all();

    for (size_t i = 0; i < n; ++i) {
        const Tensor* src = master_tensors[i];
        if (!src || src->empty()) continue;
        for (const auto& ww : worker_tensors) {
            Tensor* dst = ww[i];
            if (!dst) continue;
            const Device target_dev = dst->device;
            if (target_dev == src->device) {
                *dst = src->clone();
            } else {
                *dst = src->to(target_dev);
            }
        }
    }
    sync_all();
}

void all_reduce_sum_p2p(
    const std::vector<std::vector<Tensor*>>& replica_tensors,
    float scale) {
    if (replica_tensors.size() <= 1) {
        if (replica_tensors.size() == 1 && scale != 1.0f) {
            for (Tensor* t : replica_tensors[0]) {
                if (t && !t->empty()) {
                    DeviceScope ds(t->device);
                    scale_inplace(*t, scale);
                }
            }
        }
        return;
    }
    std::vector<std::vector<Tensor*>> workers(replica_tensors.begin() + 1, replica_tensors.end());
    reduce_to_master_p2p(replica_tensors[0], workers, scale);
    broadcast_from_master_p2p(replica_tensors[0], workers);
}

}  // namespace brotensor
