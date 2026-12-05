#include "hotloop_nn.hpp"

#include <brotensor/ops/activation.h>
#include <brotensor/ops/elementwise.h>
#include <brotensor/ops/linear.h>
#include <brotensor/ops/optim.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace brotensor::hotloop {

namespace {

constexpr uint32_t kBhliMagic = 0x494C4842u; // "BHLI"
constexpr uint32_t kBhliVersion = 1u;

uint64_t lcg_next(uint64_t& s) noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s;
}

float sigmoid_f(float z) noexcept {
    if (z >= 0.0f) {
        const float e = std::exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(z);
    return e / (1.0f + e);
}

float softplus_f(float z) noexcept {
    if (z > 16.0f) return z;
    if (z < -20.0f) return std::exp(-20.0f);
    return std::log1pf(std::exp(z));
}

uint32_t crc32_buf(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t kLut[16] = {
        0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
        0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
        0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
        0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu,
    };
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        crc = (crc >> 4) ^ kLut[crc & 0x0Fu];
        crc = (crc >> 4) ^ kLut[crc & 0x0Fu];
    }
    return ~crc;
}

void masked_softmax(const float* logits, uint32_t legal_mask, float* probs) noexcept {
    const uint32_t eff_mask = legal_mask | (1u << kStopAction);
    float max_l = -1e30f;
    for (size_t a = 0; a < kPolicyOutputs; ++a) {
        if ((eff_mask & (1u << a)) != 0) {
            max_l = std::max(max_l, logits[a]);
        }
    }
    float sum = 0.0f;
    for (size_t a = 0; a < kPolicyOutputs; ++a) {
        if ((eff_mask & (1u << a)) != 0) {
            probs[a] = std::exp(std::clamp(logits[a] - max_l, -30.0f, 30.0f));
            sum += probs[a];
        } else {
            probs[a] = 0.0f;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t a = 0; a < kPolicyOutputs; ++a) probs[a] *= inv;
}

} // namespace

void HotloopReplayBuffer::add_sample(const PolicyValueSample& s) {
    if (samples.size() >= max_samples) {
        samples.erase(samples.begin(), samples.begin() + static_cast<ptrdiff_t>(max_samples / 8));
    }
    samples.push_back(s);
}

void HotloopReplayBuffer::add_pair(const SiblingRankPair& p) {
    if (pairs.size() >= max_pairs) {
        pairs.erase(pairs.begin(), pairs.begin() + static_cast<ptrdiff_t>(max_pairs / 8));
    }
    pairs.push_back(p);
}

std::array<float, kStateDim> encode_hotloop_state(
    const std::array<float, kMirFeatDim>& mir_feats,
    const std::array<uint8_t, kNumActions>& action_counts,
    uint32_t depth,
    uint32_t max_depth,
    float code_bytes_ratio,
    uint32_t legal_action_count,
    bool step_improved) {
    std::array<float, kStateDim> out{};
    for (size_t i = 0; i < kMirFeatDim; ++i) out[i] = mir_feats[i];
    for (size_t a = 0; a < kNumActions; ++a) {
        out[kMirFeatDim + a] = std::min(1.0f, static_cast<float>(action_counts[a]) / 3.0f);
    }
    const float md = static_cast<float>(std::max<uint32_t>(1u, max_depth));
    out[kMirFeatDim + kNumActions + 0] = std::min(1.0f, static_cast<float>(depth) / md);
    out[kMirFeatDim + kNumActions + 1] = std::clamp(code_bytes_ratio * 0.5f, 0.0f, 2.0f);
    out[kMirFeatDim + kNumActions + 2] = static_cast<float>(legal_action_count) / static_cast<float>(kNumActions);
    out[kMirFeatDim + kNumActions + 3] = step_improved ? 1.0f : 0.0f;
    return out;
}

Device resolve_hotloop_device(const std::string& device_arg) {
    if (device_arg == "cpu") return Device::CPU;
    if (device_arg == "cuda") {
        if (!is_available(Device::CUDA)) throw std::runtime_error("CUDA requested but unavailable");
        return Device::CUDA;
    }
    if (device_arg == "vulkan") {
        if (!is_available(Device::VULKAN)) throw std::runtime_error("Vulkan requested but unavailable");
        return Device::VULKAN;
    }
    if (is_available(Device::CUDA)) return Device::CUDA;
    if (is_available(Device::VULKAN)) return Device::VULKAN;
    return Device::CPU;
}

HotloopPolicyValueNet::Param::Param(int rows, int cols, uint64_t& rng_seed, Device dev, bool is_bias) {
    Tensor h = Tensor::zeros_on(Device::CPU, rows, cols);
    if (!is_bias) {
        xavier_init(h, rng_seed);
    }
    w = h.to(dev);
    dw = Tensor::zeros_on(dev, rows, cols);
    m = Tensor::zeros_on(dev, rows, cols);
    v = Tensor::zeros_on(dev, rows, cols);
}

void HotloopPolicyValueNet::Param::zero_grad() { dw.zero(); }

void HotloopPolicyValueNet::Param::step(float lr, int t) {
    adam_step(w, dw, m, v, lr, 0.9f, 0.999f, 1e-8f, t);
}

HotloopPolicyValueNet::HotloopPolicyValueNet(Device dev, uint64_t seed) : dev_(dev) {
    uint64_t rng = seed;
    constexpr int D = static_cast<int>(kStateDim);
    constexpr int P = static_cast<int>(kPolicyOutputs);
    l1_w_  = Param(kHidden1, D, rng, dev_);
    l1_b_  = Param(kHidden1, 1, rng, dev_, true);
    l2_w_  = Param(kHidden2, kHidden1, rng, dev_);
    l2_b_  = Param(kHidden2, 1, rng, dev_, true);
    l3_w_  = Param(kHidden3, kHidden2, rng, dev_);
    l3_b_  = Param(kHidden3, 1, rng, dev_, true);
    pol_w_ = Param(P, kHidden3, rng, dev_);
    pol_b_ = Param(P, 1, rng, dev_, true);
    val_w_ = Param(1, kHidden3, rng, dev_);
    val_b_ = Param(1, 1, rng, dev_, true);
    vld_w_ = Param(1, kHidden3, rng, dev_);
    vld_b_ = Param(1, 1, rng, dev_, true);
}

HotloopPolicyValueNet::Activations HotloopPolicyValueNet::forward_batch_raw(
    const std::vector<float>& host_x, int B) const {
    Activations a;
    a.X = Tensor::from_host_on(dev_, host_x.data(), B, static_cast<int>(kStateDim));

    linear_forward_batched(l1_w_.w, l1_b_.w, a.X, a.H1_pre);
    relu_forward_batched(a.H1_pre, a.H1);

    linear_forward_batched(l2_w_.w, l2_b_.w, a.H1, a.H2_pre);
    relu_forward_batched(a.H2_pre, a.H2);
    add_inplace_batched(a.H2, a.H1); // residual skip connection

    linear_forward_batched(l3_w_.w, l3_b_.w, a.H2, a.H3_pre);
    relu_forward_batched(a.H3_pre, a.H3);

    linear_forward_batched(pol_w_.w, pol_b_.w, a.H3, a.Z_pol);
    linear_forward_batched(val_w_.w, val_b_.w, a.H3, a.Z_val);
    linear_forward_batched(vld_w_.w, vld_b_.w, a.H3, a.Z_vld);
    return a;
}

void HotloopPolicyValueNet::zero_grad() {
    l1_w_.zero_grad();  l1_b_.zero_grad();
    l2_w_.zero_grad();  l2_b_.zero_grad();
    l3_w_.zero_grad();  l3_b_.zero_grad();
    pol_w_.zero_grad(); pol_b_.zero_grad();
    val_w_.zero_grad(); val_b_.zero_grad();
    vld_w_.zero_grad(); vld_b_.zero_grad();
}

void HotloopPolicyValueNet::backward_batch_raw(
    const Activations& a,
    const std::vector<float>& dz_pol,
    const std::vector<float>& dz_val,
    const std::vector<float>& dz_vld,
    int B) {
    constexpr int P = static_cast<int>(kPolicyOutputs);
    Tensor dZ_pol = Tensor::from_host_on(dev_, dz_pol.data(), B, P);
    Tensor dZ_val = Tensor::from_host_on(dev_, dz_val.data(), B, 1);
    Tensor dZ_vld = Tensor::from_host_on(dev_, dz_vld.data(), B, 1);

    Tensor dH3_p = Tensor::zeros_on(dev_, B, kHidden3);
    Tensor dH3_v = Tensor::zeros_on(dev_, B, kHidden3);
    Tensor dH3_l = Tensor::zeros_on(dev_, B, kHidden3);
    linear_backward_batched(pol_w_.w, a.H3, dZ_pol, dH3_p, pol_w_.dw, pol_b_.dw);
    linear_backward_batched(val_w_.w, a.H3, dZ_val, dH3_v, val_w_.dw, val_b_.dw);
    linear_backward_batched(vld_w_.w, a.H3, dZ_vld, dH3_l, vld_w_.dw, vld_b_.dw);
    add_inplace_batched(dH3_p, dH3_v);
    add_inplace_batched(dH3_p, dH3_l);

    Tensor dH3_pre = Tensor::zeros_on(dev_, B, kHidden3);
    relu_backward_batched(a.H3_pre, dH3_p, dH3_pre);

    Tensor dH2 = Tensor::zeros_on(dev_, B, kHidden2);
    linear_backward_batched(l3_w_.w, a.H2, dH3_pre, dH2, l3_w_.dw, l3_b_.dw);

    Tensor dH2_act = Tensor::zeros_on(dev_, B, kHidden2);
    relu_backward_batched(a.H2_pre, dH2, dH2_act);

    Tensor dH1 = Tensor::zeros_on(dev_, B, kHidden1);
    linear_backward_batched(l2_w_.w, a.H1, dH2_act, dH1, l2_w_.dw, l2_b_.dw);
    add_inplace_batched(dH1, dH2);

    Tensor dH1_pre = Tensor::zeros_on(dev_, B, kHidden1);
    relu_backward_batched(a.H1_pre, dH1, dH1_pre);

    Tensor dX = Tensor::zeros_on(dev_, B, static_cast<int>(kStateDim));
    linear_backward_batched(l1_w_.w, a.X, dH1_pre, dX, l1_w_.dw, l1_b_.dw);
}

void HotloopPolicyValueNet::adam_update(float lr) {
    ++adam_step_;
    l1_w_.step(lr, adam_step_);  l1_b_.step(lr, adam_step_);
    l2_w_.step(lr, adam_step_);  l2_b_.step(lr, adam_step_);
    l3_w_.step(lr, adam_step_);  l3_b_.step(lr, adam_step_);
    pol_w_.step(lr, adam_step_); pol_b_.step(lr, adam_step_);
    val_w_.step(lr, adam_step_); val_b_.step(lr, adam_step_);
    vld_w_.step(lr, adam_step_); vld_b_.step(lr, adam_step_);
}

std::vector<PolicyValuePred> HotloopPolicyValueNet::predict_batch(
    const std::vector<std::array<float, kStateDim>>& states,
    const std::vector<uint32_t>& legal_masks) const {
    const int B = static_cast<int>(states.size());
    std::vector<PolicyValuePred> out(states.size());
    if (B == 0) return out;

    std::vector<float> host_x(static_cast<size_t>(B) * kStateDim);
    for (int i = 0; i < B; ++i) {
        std::memcpy(&host_x[static_cast<size_t>(i) * kStateDim], states[static_cast<size_t>(i)].data(),
                    sizeof(float) * kStateDim);
    }

    Activations a = forward_batch_raw(host_x, B);
    Tensor pol_h = a.Z_pol.to(Device::CPU);
    Tensor val_h = a.Z_val.to(Device::CPU);
    Tensor vld_h = a.Z_vld.to(Device::CPU);
    const float* pol_p = pol_h.host_f32();
    const float* val_p = val_h.host_f32();
    const float* vld_p = vld_h.host_f32();

    for (int i = 0; i < B; ++i) {
        PolicyValuePred& pr = out[static_cast<size_t>(i)];
        const float* lg = pol_p + static_cast<size_t>(i) * kPolicyOutputs;
        std::memcpy(pr.policy_logits.data(), lg, sizeof(float) * kPolicyOutputs);
        masked_softmax(lg, legal_masks[static_cast<size_t>(i)], pr.policy_probs.data());
        pr.value_log2_speedup = val_p[i];
        pr.proof_valid_logit = vld_p[i];
        pr.proof_valid_prob = sigmoid_f(vld_p[i]);
    }
    return out;
}

PolicyValuePred HotloopPolicyValueNet::predict(
    const std::array<float, kStateDim>& state, uint32_t legal_mask) const {
    return predict_batch({state}, {legal_mask})[0];
}

TrainMetrics HotloopPolicyValueNet::train_from_replay(
    const HotloopReplayBuffer& replay,
    const TrainConfig& cfg,
    uint64_t& rng_state) {
    TrainMetrics last_m;
    if (replay.samples.empty()) return last_m;

    std::vector<size_t> order(replay.samples.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;

    std::vector<size_t> pair_order(replay.pairs.size());
    for (size_t i = 0; i < pair_order.size(); ++i) pair_order[i] = i;

    for (int ep = 0; ep < cfg.epochs; ++ep) {
        for (size_t i = order.size(); i > 1; --i) {
            std::swap(order[i - 1], order[lcg_next(rng_state) % i]);
        }
        for (size_t i = pair_order.size(); i > 1; --i) {
            std::swap(pair_order[i - 1], pair_order[lcg_next(rng_state) % i]);
        }

        double ep_pol = 0.0, ep_val = 0.0, ep_vld = 0.0, ep_rnk = 0.0;
        size_t n_pol = 0, n_val = 0, n_vld = 0, n_rnk = 0;
        size_t pair_cur = 0;

        for (size_t off = 0; off < order.size(); off += static_cast<size_t>(cfg.batch_size)) {
            const int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(cfg.batch_size), order.size() - off));
            std::vector<float> host_x(static_cast<size_t>(B) * kStateDim);
            for (int i = 0; i < B; ++i) {
                std::memcpy(&host_x[static_cast<size_t>(i) * kStateDim],
                            replay.samples[order[off + static_cast<size_t>(i)]].state.data(),
                            sizeof(float) * kStateDim);
            }

            Activations a = forward_batch_raw(host_x, B);
            Tensor pol_h = a.Z_pol.to(Device::CPU);
            Tensor val_h = a.Z_val.to(Device::CPU);
            Tensor vld_h = a.Z_vld.to(Device::CPU);
            const float* pol_p = pol_h.host_f32();
            const float* val_p = val_h.host_f32();
            const float* vld_p = vld_h.host_f32();

            std::vector<float> dz_pol(static_cast<size_t>(B) * kPolicyOutputs, 0.0f);
            std::vector<float> dz_val(static_cast<size_t>(B), 0.0f);
            std::vector<float> dz_vld(static_cast<size_t>(B), 0.0f);
            const float inv_b = 1.0f / static_cast<float>(B);

            for (int i = 0; i < B; ++i) {
                const PolicyValueSample& s = replay.samples[order[off + static_cast<size_t>(i)]];
                float probs[kPolicyOutputs];
                masked_softmax(pol_p + static_cast<size_t>(i) * kPolicyOutputs, s.legal_mask, probs);
                const uint32_t eff_mask = s.legal_mask | (1u << kStopAction);
                float t_sum = 0.0f;
                for (size_t k = 0; k < kPolicyOutputs; ++k) {
                    if ((eff_mask & (1u << k)) != 0) t_sum += s.policy_target[k];
                }
                if (t_sum > 1e-6f) {
                    for (size_t k = 0; k < kPolicyOutputs; ++k) {
                        if ((eff_mask & (1u << k)) == 0) continue;
                        const float tk = s.policy_target[k] / t_sum;
                        if (tk > 0.0f) {
                            ep_pol += -static_cast<double>(tk * std::log(std::max(1e-7f, probs[k])));
                        }
                        dz_pol[static_cast<size_t>(i) * kPolicyOutputs + k] = (probs[k] - tk) * inv_b;
                    }
                    ++n_pol;
                }

                if (s.has_value_target) {
                    const float err = val_p[i] - s.value_target;
                    // Smooth Huber loss (delta = 1.0)
                    const float ae = std::fabs(err);
                    ep_val += static_cast<double>((ae <= 1.0f) ? (0.5f * err * err) : (ae - 0.5f));
                    const float g = std::clamp(err, -1.0f, 1.0f);
                    dz_val[static_cast<size_t>(i)] = cfg.value_weight * g * inv_b;
                    ++n_val;
                }

                const float pv = sigmoid_f(vld_p[i]);
                const float y = s.proof_valid;
                ep_vld += static_cast<double>(softplus_f(vld_p[i]) - y * vld_p[i]);
                dz_vld[static_cast<size_t>(i)] = cfg.validity_weight * (pv - y) * inv_b;
                ++n_vld;
            }

            zero_grad();
            backward_batch_raw(a, dz_pol, dz_val, dz_vld, B);

            // Pairwise Bradley-Terry ranking step on sibling hotloop pairs (accumulates into dw before Adam)
            if (!pair_order.empty() && cfg.rank_weight > 0.0f) {
                const int PB = static_cast<int>(std::min<size_t>(16u, pair_order.size()));
                std::vector<float> px(static_cast<size_t>(2 * PB) * kStateDim);
                for (int pi = 0; pi < PB; ++pi) {
                    const SiblingRankPair& pr = replay.pairs[pair_order[(pair_cur + static_cast<size_t>(pi)) % pair_order.size()]];
                    std::memcpy(&px[static_cast<size_t>(2 * pi) * kStateDim], pr.state_fast.data(), sizeof(float) * kStateDim);
                    std::memcpy(&px[static_cast<size_t>(2 * pi + 1) * kStateDim], pr.state_slow.data(), sizeof(float) * kStateDim);
                }
                pair_cur = (pair_cur + static_cast<size_t>(PB)) % pair_order.size();

                Activations pa = forward_batch_raw(px, 2 * PB);
                Tensor pval_h = pa.Z_val.to(Device::CPU);
                const float* vp = pval_h.host_f32();
                std::vector<float> pdz_pol(static_cast<size_t>(2 * PB) * kPolicyOutputs, 0.0f);
                std::vector<float> pdz_val(static_cast<size_t>(2 * PB), 0.0f);
                std::vector<float> pdz_vld(static_cast<size_t>(2 * PB), 0.0f);
                const float inv_pb = cfg.rank_weight / static_cast<float>(PB);
                for (int pi = 0; pi < PB; ++pi) {
                    const float diff = vp[2 * pi + 1] - vp[2 * pi]; // want v_fast > v_slow -> diff < 0
                    ep_rnk += static_cast<double>(softplus_f(diff));
                    const float g = sigmoid_f(diff) * inv_pb;
                    pdz_val[static_cast<size_t>(2 * pi)] = -g;
                    pdz_val[static_cast<size_t>(2 * pi + 1)] = g;
                    ++n_rnk;
                }
                backward_batch_raw(pa, pdz_pol, pdz_val, pdz_vld, 2 * PB);
            }

            adam_update(cfg.lr);
        }

        last_m.policy_loss = (n_pol > 0) ? static_cast<float>(ep_pol / static_cast<double>(n_pol)) : 0.0f;
        last_m.value_loss = (n_val > 0) ? static_cast<float>(ep_val / static_cast<double>(n_val)) : 0.0f;
        last_m.validity_loss = (n_vld > 0) ? static_cast<float>(ep_vld / static_cast<double>(n_vld)) : 0.0f;
        last_m.rank_loss = (n_rnk > 0) ? static_cast<float>(ep_rnk / static_cast<double>(n_rnk)) : 0.0f;
        last_m.total_loss = last_m.policy_loss + cfg.value_weight * last_m.value_loss +
                            cfg.validity_weight * last_m.validity_loss + cfg.rank_weight * last_m.rank_loss;
    }
    return last_m;
}

bool HotloopPolicyValueNet::save_bhli(const std::string& path) const {
    std::vector<uint8_t> payload;
    auto append_raw = [&](const void* src, size_t n) {
        const auto* bytes = static_cast<const uint8_t*>(src);
        payload.insert(payload.end(), bytes, bytes + n);
    };
    auto append_tensor = [&](const Tensor& t) {
        Tensor h = t.to(Device::CPU);
        const size_t n = static_cast<size_t>(h.rows) * static_cast<size_t>(h.cols);
        append_raw(h.host_f32(), n * sizeof(float));
    };

    const uint32_t hdr[6] = {
        kBhliMagic, kBhliVersion,
        static_cast<uint32_t>(kStateDim),
        static_cast<uint32_t>(kHidden1),
        static_cast<uint32_t>(kHidden3),
        static_cast<uint32_t>(kPolicyOutputs),
    };
    append_raw(hdr, sizeof(hdr));
    append_tensor(l1_w_.w);  append_tensor(l1_b_.w);
    append_tensor(l2_w_.w);  append_tensor(l2_b_.w);
    append_tensor(l3_w_.w);  append_tensor(l3_b_.w);
    append_tensor(pol_w_.w); append_tensor(pol_b_.w);
    append_tensor(val_w_.w); append_tensor(val_b_.w);
    append_tensor(vld_w_.w); append_tensor(vld_b_.w);

    const uint32_t crc = crc32_buf(payload.data(), payload.size());
    append_raw(&crc, sizeof(crc));

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return static_cast<bool>(ofs);
}

bool HotloopPolicyValueNet::load_bhli(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (data.size() < 28u) return false;

    uint32_t stored_crc = 0;
    std::memcpy(&stored_crc, data.data() + data.size() - 4u, 4u);
    if (crc32_buf(data.data(), data.size() - 4u) != stored_crc) return false;

    uint32_t hdr[6]{};
    std::memcpy(hdr, data.data(), sizeof(hdr));
    if (hdr[0] != kBhliMagic || hdr[1] != kBhliVersion ||
        hdr[2] != kStateDim || hdr[3] != kHidden1 ||
        hdr[4] != kHidden3 || hdr[5] != kPolicyOutputs) {
        return false;
    }

    size_t cursor = sizeof(hdr);
    auto read_tensor = [&](Tensor& t, int rows, int cols) -> bool {
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);
        if (cursor + bytes > data.size() - 4u) return false;
        std::vector<float> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        std::memcpy(buf.data(), data.data() + cursor, bytes);
        cursor += bytes;
        t = Tensor::from_host_on(dev_, buf.data(), rows, cols);
        return true;
    };

    constexpr int D = static_cast<int>(kStateDim);
    constexpr int P = static_cast<int>(kPolicyOutputs);
    return read_tensor(l1_w_.w, kHidden1, D) && read_tensor(l1_b_.w, kHidden1, 1) &&
           read_tensor(l2_w_.w, kHidden2, kHidden1) && read_tensor(l2_b_.w, kHidden2, 1) &&
           read_tensor(l3_w_.w, kHidden3, kHidden2) && read_tensor(l3_b_.w, kHidden3, 1) &&
           read_tensor(pol_w_.w, P, kHidden3) && read_tensor(pol_b_.w, P, 1) &&
           read_tensor(val_w_.w, 1, kHidden3) && read_tensor(val_b_.w, 1, 1) &&
           read_tensor(vld_w_.w, 1, kHidden3) && read_tensor(vld_b_.w, 1, 1);
}

} // namespace brotensor::hotloop
