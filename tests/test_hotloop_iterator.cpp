#include "../tools/hotloop_nn.hpp"

#include <brass/mir/loop_opt.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <brotensor/runtime.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

void test_nn_train_and_checkpoint(brotensor::Device dev, const char* tag) {
    using namespace brotensor::hotloop;
    std::printf("[test_hotloop_iterator] Testing HotloopPolicyValueNet on %s...\n", tag);

    HotloopPolicyValueNet net(dev, 0x12345678ULL);
    HotloopReplayBuffer replay;
    uint64_t rng = 0xDEADBEEFULL;

    // Build synthetic separable policy/value/validity + sibling-ranking replay samples
    for (int i = 0; i < 48; ++i) {
        PolicyValueSample s;
        const bool is_swar_like = (i % 2 == 0);
        s.state[0] = 0.5f;
        s.state[43] = is_swar_like ? 1.0f : 0.0f;
        s.state[40] = is_swar_like ? 0.0f : 1.0f;
        s.legal_mask = (1u << 19) | (1u << 10) | (1u << 0);
        s.policy_target[is_swar_like ? 19 : 10] = 1.0f;
        s.value_target = is_swar_like ? 2.0f : 0.8f;
        s.proof_valid = 1.0f;
        s.has_value_target = true;
        replay.add_sample(s);

        if (is_swar_like) {
            SiblingRankPair pr;
            pr.state_fast = s.state;
            pr.state_slow = s.state;
            pr.state_slow[43] = 0.0f;
            pr.state_slow[40] = 1.0f;
            replay.add_pair(pr);
        }
    }

    TrainConfig t1;
    t1.epochs = 1;
    t1.batch_size = 16;
    t1.lr = 5e-3f;
    TrainMetrics m0 = net.train_from_replay(replay, t1, rng);

    TrainConfig t2;
    t2.epochs = 25;
    t2.batch_size = 16;
    t2.lr = 5e-3f;
    TrainMetrics m1 = net.train_from_replay(replay, t2, rng);

    std::printf("  [%s] initial_loss=%.4f -> final_loss=%.4f (pol=%.4f val=%.4f vld=%.4f rnk=%.4f)\n",
                tag, m0.total_loss, m1.total_loss, m1.policy_loss, m1.value_loss, m1.validity_loss, m1.rank_loss);
    CHECK_TRUE(std::isfinite(m1.total_loss));
    CHECK_TRUE(m1.total_loss < m0.total_loss * 0.55f);

    // Check learned policy & value preference
    std::array<float, kStateDim> st_swar{};
    st_swar[0] = 0.5f;
    st_swar[43] = 1.0f;
    std::array<float, kStateDim> st_div{};
    st_div[0] = 0.5f;
    st_div[40] = 1.0f;
    uint32_t mask = (1u << 19) | (1u << 10) | (1u << 0);
    auto p_swar = net.predict(st_swar, mask);
    auto p_div = net.predict(st_div, mask);
    CHECK_TRUE(p_swar.policy_probs[19] > p_swar.policy_probs[10]);
    CHECK_TRUE(p_div.policy_probs[10] > p_div.policy_probs[19]);
    CHECK_TRUE(p_swar.value_log2_speedup > p_div.value_log2_speedup);
    CHECK_TRUE(p_swar.proof_valid_prob > 0.7f);

    // Checkpoint roundtrip test
    std::string ckpt = (std::filesystem::temp_directory_path() / ("test_hotloop_" + std::string(tag) + ".bhli")).string();
    CHECK_TRUE(net.save_bhli(ckpt));
    HotloopPolicyValueNet loaded(dev, 0x99999999ULL);
    CHECK_TRUE(loaded.load_bhli(ckpt));
    auto p_loaded = loaded.predict(st_swar, mask);
    CHECK_TRUE(std::fabs(p_loaded.value_log2_speedup - p_swar.value_log2_speedup) < 1e-4f);
    CHECK_TRUE(std::fabs(p_loaded.policy_probs[19] - p_swar.policy_probs[19]) < 1e-4f);
    std::filesystem::remove(ckpt);
}

void test_end_to_end_4gate_integration() {
    using namespace brass::superopt;
    std::printf("[test_hotloop_iterator] Testing 4-gate brass integration from brotensor...\n");
    auto corpus = build_default_hotloop_corpus();
    CHECK_TRUE(corpus.size() == 12u);

    HotloopEvalConfig cfg;
    cfg.fuzz_cases = 8;
    cfg.timing_samples = 5;
    cfg.run_gate3_isel = true;
    cfg.run_gate3_arm64 = true;
    cfg.run_gate4_timing = true;

    // Verify SWAR on utf8_ascii_prefix_scan achieves proven > 1.2x win
    const HotloopSpec& sp = corpus[0];
    const brass::Function* base = sp.function();
    CHECK_TRUE(base != nullptr);
    brass::Module cand_mod("test_swar_cand");
    brass::Function* cand = brass::clone_function(*base, cand_mod, base->name());
    cand->rebuild_cfg_predecessors();
    CHECK_TRUE(apply_hotloop_action(*cand, cand_mod, HotloopAction::SwarAsciiByteScan));

    auto bt = benchmark_hotloop_baseline(*base, sp.abi, cfg);
    CHECK_TRUE(bt.valid);
    std::vector<HotloopCegisCase> cegis;
    auto ev = evaluate_hotloop_candidate(*base, *cand, sp.abi, &bt, cegis, cfg);
    std::printf("  [utf8_ascii_prefix_scan] proven=%d speedup=%.3fx (N64=%.3fx N4096=%.3fx)\n",
                ev.fully_proven ? 1 : 0, ev.geomean_speedup, ev.speedup_n64, ev.speedup_n4096);
    if (!ev.fully_proven) {
        std::fprintf(stderr, "  [utf8_ascii_prefix_scan] diagnostic: %s\n", ev.diagnostic.c_str());
    }
    CHECK_TRUE(ev.fully_proven);
    CHECK_TRUE(ev.geomean_speedup > 1.2);
}

} // namespace

int main() {
    brotensor::init();
    test_nn_train_and_checkpoint(brotensor::Device::CPU, "cpu");
    if (brotensor::is_available(brotensor::Device::VULKAN)) {
        test_nn_train_and_checkpoint(brotensor::Device::VULKAN, "vulkan");
    }
    test_end_to_end_4gate_integration();
    if (g_failures > 0) {
        std::fprintf(stderr, "[test_hotloop_iterator] FAILED (%d checks)\n", g_failures);
        return 1;
    }
    std::printf("[test_hotloop_iterator] ALL PASSED\n");
    return 0;
}
