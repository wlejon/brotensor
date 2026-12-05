#pragma once

#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brotensor/runtime.h>
#include <brotensor/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace brotensor::hotloop {

inline constexpr size_t kMirFeatDim = brass::superopt::kHotloopFeatureDim;     // 64
inline constexpr size_t kNumActions = brass::superopt::kNumHotloopActions;    // 20
inline constexpr size_t kPolicyOutputs = kNumActions + 1;                     // 20 actions + STOP (20)
inline constexpr size_t kStopAction = kNumActions;                            // 20
inline constexpr size_t kStateDim = kMirFeatDim + kNumActions + 4;            // 88

inline constexpr int kHidden1 = 128;
inline constexpr int kHidden2 = 128;
inline constexpr int kHidden3 = 64;

struct PolicyValuePred {
    std::array<float, kPolicyOutputs> policy_probs{};
    std::array<float, kPolicyOutputs> policy_logits{};
    float value_log2_speedup = 0.0f;
    float proof_valid_prob = 0.5f;
    float proof_valid_logit = 0.0f;
};

struct PolicyValueSample {
    std::array<float, kStateDim> state{};
    uint32_t legal_mask = 0; // bit 0..19 actions, bit 20 STOP
    std::array<float, kPolicyOutputs> policy_target{};
    float value_target = 0.0f;     // log2(geomean_speedup)
    float proof_valid = 0.0f;      // 1.0 if all 4 gates passed else 0.0
    bool has_value_target = false; // true if Gate 4 timed
};

struct SiblingRankPair {
    std::array<float, kStateDim> state_fast{};
    std::array<float, kStateDim> state_slow{};
    float weight = 1.0f;
};

struct TrainMetrics {
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float validity_loss = 0.0f;
    float rank_loss = 0.0f;
    float total_loss = 0.0f;
};

struct TrainConfig {
    int epochs = 12;
    int batch_size = 32;
    float lr = 2.5e-3f;
    float value_weight = 1.0f;
    float validity_weight = 0.5f;
    float rank_weight = 0.5f;
};

struct HotloopReplayBuffer {
    std::vector<PolicyValueSample> samples;
    std::vector<SiblingRankPair> pairs;
    size_t max_samples = 8192;
    size_t max_pairs = 4096;

    void add_sample(const PolicyValueSample& s);
    void add_pair(const SiblingRankPair& p);
};

// Build the 88-float neural state vector from MIR features + action history + search progress.
std::array<float, kStateDim> encode_hotloop_state(
    const std::array<float, kMirFeatDim>& mir_feats,
    const std::array<uint8_t, kNumActions>& action_counts,
    uint32_t depth,
    uint32_t max_depth,
    float code_bytes_ratio,
    uint32_t legal_action_count,
    bool step_improved);

// Resolve "--device auto|cpu|vulkan|cuda" (auto prefers CUDA -> Vulkan -> CPU).
Device resolve_hotloop_device(const std::string& device_arg);

class HotloopPolicyValueNet {
public:
    HotloopPolicyValueNet(Device dev, uint64_t seed);

    Device device() const noexcept { return dev_; }

    // Single-state inference with masked softmax over legal actions (+ STOP).
    PolicyValuePred predict(const std::array<float, kStateDim>& state, uint32_t legal_mask) const;

    // Batched inference on `dev_`.
    std::vector<PolicyValuePred> predict_batch(
        const std::vector<std::array<float, kStateDim>>& states,
        const std::vector<uint32_t>& legal_masks) const;

    // Run online replay training epochs on `dev_`, updating Adam state & returning final epoch losses.
    TrainMetrics train_from_replay(const HotloopReplayBuffer& replay,
                                   const TrainConfig& cfg,
                                   uint64_t& rng_state);

    bool save_bhli(const std::string& path) const;
    bool load_bhli(const std::string& path);

private:
    struct Param {
        Tensor w, dw, m, v;
        Param() = default;
        Param(int rows, int cols, uint64_t& rng_seed, Device dev, bool is_bias = false);
        void zero_grad();
        void step(float lr, int t);
    };

    struct Activations {
        Tensor X, H1_pre, H1, H2_pre, H2, H3_pre, H3, Z_pol, Z_val, Z_vld;
    };

    Activations forward_batch_raw(const std::vector<float>& host_x, int B) const;
    void zero_grad();
    void backward_batch_raw(const Activations& a,
                            const std::vector<float>& dz_pol,
                            const std::vector<float>& dz_val,
                            const std::vector<float>& dz_vld,
                            int B);
    void adam_update(float lr);

    Device dev_ = Device::CPU;
    int adam_step_ = 0;

    Param l1_w_, l1_b_;
    Param l2_w_, l2_b_;
    Param l3_w_, l3_b_;
    Param pol_w_, pol_b_;
    Param val_w_, val_b_;
    Param vld_w_, vld_b_;
};

} // namespace brotensor::hotloop
