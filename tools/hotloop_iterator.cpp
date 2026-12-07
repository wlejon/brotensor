#include "hotloop_nn.hpp"

#include <brass/mir/loop_opt.hpp>
#include <brass/mir/printer.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <brass/superopt/topology_search.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace brotensor::hotloop {
namespace {

struct CliConfig {
    uint32_t rounds = 6;
    uint32_t rollouts = 20;
    uint32_t max_depth = 4;
    uint64_t seed = 0xB4071009ULL;
    float c_puct = 1.4f;
    std::string device_arg = "auto";
    std::string mir_dir;
    std::string emit_inc;
    std::string emit_mir;
    std::string report_json;
    std::string save_model;
    std::string load_model;
    bool verify_arm64 = true;
};

CliConfig parse_args(int argc, char** argv) {
    CliConfig c;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + f);
            return argv[++i];
        };
        if (arg == "--rounds") c.rounds = static_cast<uint32_t>(std::stoul(need("--rounds")));
        else if (arg == "--rollouts") c.rollouts = static_cast<uint32_t>(std::stoul(need("--rollouts")));
        else if (arg == "--max-depth") c.max_depth = static_cast<uint32_t>(std::stoul(need("--max-depth")));
        else if (arg == "--seed") c.seed = std::stoull(need("--seed"), nullptr, 0);
        else if (arg == "--c-puct") c.c_puct = std::stof(need("--c-puct"));
        else if (arg == "--device") c.device_arg = need("--device");
        else if (arg == "--mir-dir") c.mir_dir = need("--mir-dir");
        else if (arg == "--emit-inc") c.emit_inc = need("--emit-inc");
        else if (arg == "--emit-mir") c.emit_mir = need("--emit-mir");
        else if (arg == "--report-json") c.report_json = need("--report-json");
        else if (arg == "--save-model") c.save_model = need("--save-model");
        else if (arg == "--load-model") c.load_model = need("--load-model");
        else if (arg == "--no-arm64") c.verify_arm64 = false;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: brotensor_hotloop_iterator [--rounds R] [--rollouts K] [--max-depth D] "
                         "[--device auto|cpu|vulkan|cuda] [--mir-dir path] [--emit-inc path] "
                         "[--emit-mir path] [--report-json path] [--save-model path] [--load-model path]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    return c;
}

struct SearchNode {
    std::unique_ptr<brass::Module> mod;
    std::string fn_name;
    uint64_t mir_hash = 0;
    uint32_t depth = 0;
    std::vector<brass::superopt::HotloopAction> path;
    std::array<uint8_t, kNumActions> action_counts{};
    std::array<float, kStateDim> state{};
    uint32_t legal_mask = 0;

    bool evaluated = false;
    brass::superopt::HotloopEvalResult eval{};
    float empirical_value = 0.0f; // log2(geomean_speedup) if proven else -0.5

    PolicyValuePred prior{};
    uint32_t visits = 0;
    double value_sum = 0.0;
    std::array<uint32_t, kPolicyOutputs> edge_visits{};
    std::array<double, kPolicyOutputs> edge_value_sum{};
    std::array<int, kNumActions> children{};

    SearchNode() { children.fill(-1); }
};

struct RoundTelemetry {
    uint32_t round = 0;
    uint32_t evaluations = 0;
    uint32_t proofs_passed = 0;
    uint32_t cegis_rejections = 0;
    uint32_t proven_winners = 0;
    double geomean_speedup = 1.0;
    TrainMetrics train{};
};

struct KernelContext {
    brass::superopt::HotloopSpec spec;
    brass::superopt::HotloopBaselineTiming baseline;
    std::vector<brass::superopt::HotloopCegisCase> cegis_bank;
    std::unordered_map<uint64_t, brass::superopt::HotloopEvalResult> eval_cache;
    brass::superopt::HotloopWinnerRecord best_winner;
};

int create_root_node(std::vector<SearchNode>& tree,
                     const KernelContext& kc,
                     const HotloopPolicyValueNet& net,
                     uint32_t max_depth) {
    const brass::Function* base = kc.spec.function();
    SearchNode root;
    root.mod = std::make_unique<brass::Module>("puct_root");
    brass::Function* fn = brass::clone_function(*base, *root.mod, base->name());
    fn->rebuild_cfg_predecessors();
    root.fn_name = std::string(base->name());
    root.mir_hash = brass::superopt::canonical_mir_hash(*fn);
    root.depth = 0;
    root.legal_mask = brass::superopt::compute_legal_hotloop_actions(*fn, 0);
    auto mir_f = brass::superopt::extract_hotloop_features(*fn);
    uint32_t legal_cnt = static_cast<uint32_t>(std::popcount(root.legal_mask));
    root.state = encode_hotloop_state(mir_f, root.action_counts, 0, max_depth, 1.0f, legal_cnt, false);
    root.prior = net.predict(root.state, root.legal_mask);
    root.evaluated = true;
    root.eval.fully_proven = true;
    root.eval.gate1_fuzz_passed = true;
    root.eval.gate2_mir_smt_proven = true;
    root.eval.gate3_x64_isel_ok = true;
    root.eval.gate3_arm64_isel_ok = true;
    root.eval.gate4_timed = kc.baseline.valid;
    root.eval.baseline_ns_n64 = kc.baseline.ns_n64;
    root.eval.baseline_ns_n4096 = kc.baseline.ns_n4096;
    root.eval.candidate_ns_n64 = kc.baseline.ns_n64;
    root.eval.candidate_ns_n4096 = kc.baseline.ns_n4096;
    root.eval.geomean_speedup = 1.0;
    root.empirical_value = 0.0f;

    tree.push_back(std::move(root));
    return 0;
}

std::string emit_rounds_json_field(const std::vector<RoundTelemetry>& history, const std::string& dev_str) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(5);
    os << "  \"device\": \"" << dev_str << "\",\n";
    os << "  \"rounds\": [\n";
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& r = history[i];
        os << "    {\"round\": " << r.round
           << ", \"evaluations\": " << r.evaluations
           << ", \"proofs_passed\": " << r.proofs_passed
           << ", \"cegis_rejections\": " << r.cegis_rejections
           << ", \"proven_winners\": " << r.proven_winners
           << ", \"geomean_speedup\": " << r.geomean_speedup
           << ", \"policy_loss\": " << r.train.policy_loss
           << ", \"value_loss\": " << r.train.value_loss
           << ", \"validity_loss\": " << r.train.validity_loss
           << ", \"rank_loss\": " << r.train.rank_loss
           << ", \"total_loss\": " << r.train.total_loss
           << "}" << ((i + 1 < history.size()) ? "," : "") << "\n";
    }
    os << "  ]";
    return os.str();
}

} // namespace
} // namespace brotensor::hotloop

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        using namespace brotensor;
        using namespace brotensor::hotloop;
        using namespace brass::superopt;

        brotensor::init();
        const CliConfig cfg = parse_args(argc, argv);
        const Device dev = resolve_hotloop_device(cfg.device_arg);
        const std::string dev_str = device_name(dev);
        std::printf("[hotloop-iterator] Device=%s rounds=%u rollouts=%u max_depth=%u\n",
                    dev_str.c_str(), cfg.rounds, cfg.rollouts, cfg.max_depth);

        auto corpus = build_default_hotloop_corpus();
        if (!cfg.mir_dir.empty()) {
            auto extra = load_hotloops_from_mir_path(cfg.mir_dir);
            std::printf("[hotloop-iterator] Loaded %zu external .mir hotloops from %s\n",
                        extra.size(), cfg.mir_dir.c_str());
            for (auto& e : extra) corpus.push_back(std::move(e));
        }

        HotloopEvalConfig eval_cfg;
        eval_cfg.seed = cfg.seed;
        eval_cfg.fuzz_cases = 16;
        eval_cfg.timing_samples = 7;
        eval_cfg.run_gate3_isel = true;
        eval_cfg.run_gate3_arm64 = cfg.verify_arm64;
        eval_cfg.run_gate4_timing = true;

        std::vector<KernelContext> kernels;
        kernels.reserve(corpus.size());
        for (auto& sp : corpus) {
            KernelContext kc;
            kc.spec = std::move(sp);
            const brass::Function* base = kc.spec.function();
            if (!base) continue;
            kc.baseline = benchmark_hotloop_baseline(*base, kc.spec.abi, eval_cfg);
            kc.best_winner.name = kc.spec.name;
            kc.best_winner.origin = kc.spec.source_origin;
            kc.best_winner.abi = kc.spec.abi;
            kc.best_winner.eval.geomean_speedup = 1.0;
            kc.best_winner.eval.speedup_n64 = 1.0;
            kc.best_winner.eval.speedup_n4096 = 1.0;
            kc.best_winner.eval.baseline_ns_n64 = kc.baseline.ns_n64;
            kc.best_winner.eval.baseline_ns_n4096 = kc.baseline.ns_n4096;
            kc.best_winner.eval.candidate_ns_n64 = kc.baseline.ns_n64;
            kc.best_winner.eval.candidate_ns_n4096 = kc.baseline.ns_n4096;
            kc.best_winner.eval.baseline_code_bytes = kc.baseline.code_bytes;
            kc.best_winner.eval.candidate_code_bytes = kc.baseline.code_bytes;
            kc.best_winner.winner_mir = brass::to_string(*base);
            kernels.push_back(std::move(kc));
        }

        HotloopPolicyValueNet net(dev, cfg.seed ^ 0x5A5A5A5AULL);
        if (!cfg.load_model.empty()) {
            if (net.load_bhli(cfg.load_model)) {
                std::printf("[hotloop-iterator] Loaded checkpoint: %s\n", cfg.load_model.c_str());
            }
        }

        HotloopReplayBuffer replay;
        uint64_t rng = cfg.seed;
        std::vector<RoundTelemetry> history;
        uint32_t total_smt_proofs = 0;
        uint32_t total_cegis_rej = 0;

        for (uint32_t round = 1; round <= cfg.rounds; ++round) {
            RoundTelemetry rt;
            rt.round = round;

            for (auto& kc : kernels) {
                const brass::Function* base = kc.spec.function();
                std::vector<SearchNode> tree;
                tree.reserve(cfg.rollouts * 2 + 4);
                create_root_node(tree, kc, net, cfg.max_depth);

                for (uint32_t roll = 0; roll < cfg.rollouts; ++roll) {
                    int cur = 0;
                    std::vector<std::pair<int, size_t>> traj;

                    float leaf_value = 0.0f;
                    while (true) {
                        SearchNode& node = tree[static_cast<size_t>(cur)];
                        const uint32_t eff_mask = (node.depth < cfg.max_depth)
                            ? (node.legal_mask | (1u << kStopAction))
                            : (1u << kStopAction);

                        // PUCT action selection with exploration bonus + mild Dirichlet-like jitter on round 1.
                        const double sqrt_n = std::sqrt(static_cast<double>(node.visits + 1u));
                        size_t best_a = kStopAction;
                        double best_score = -1e18;
                        for (size_t a = 0; a < kPolicyOutputs; ++a) {
                            if ((eff_mask & (1u << a)) == 0) continue;
                            const uint32_t na = node.edge_visits[a];
                            const double q = (na > 0) ? (node.edge_value_sum[a] / static_cast<double>(na))
                                                      : static_cast<double>(node.prior.value_log2_speedup);
                            const double u = static_cast<double>(cfg.c_puct) *
                                             static_cast<double>(node.prior.policy_probs[a]) *
                                             (sqrt_n / static_cast<double>(1u + na));
                            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                            const double eps = (round == 1) ? (static_cast<double>(rng & 0xFFFFu) / 65536.0) * 0.08 : 0.01;
                            const double sc = q + u + eps;
                            if (sc > best_score) {
                                best_score = sc;
                                best_a = a;
                            }
                        }

                        traj.emplace_back(cur, best_a);
                        if (best_a == kStopAction || node.depth >= cfg.max_depth) {
                            leaf_value = node.empirical_value;
                            break;
                        }

                        if (node.children[best_a] >= 0) {
                            cur = node.children[best_a];
                            continue;
                        }

                        // Expand new child node via action `best_a`.
                        SearchNode child;
                        child.mod = std::make_unique<brass::Module>("puct_child");
                        brass::Function* parent_fn = node.mod->get_function(node.fn_name);
                        brass::Function* cand_fn = brass::clone_function(*parent_fn, *child.mod, node.fn_name);
                        cand_fn->rebuild_cfg_predecessors();
                        child.fn_name = node.fn_name;
                        child.depth = node.depth + 1;
                        child.path = node.path;
                        child.path.push_back(static_cast<HotloopAction>(best_a));
                        child.action_counts = node.action_counts;
                        child.action_counts[best_a] = static_cast<uint8_t>(std::min<int>(255, child.action_counts[best_a] + 1));

                        const bool applied = apply_hotloop_action(*cand_fn, *child.mod, static_cast<HotloopAction>(best_a));
                        const uint64_t ch_hash = applied ? canonical_mir_hash(*cand_fn) : node.mir_hash;
                        child.mir_hash = ch_hash;

                        if (!applied || ch_hash == node.mir_hash) {
                            child.evaluated = true;
                            child.eval.fully_proven = false;
                            child.empirical_value = -0.35f;
                            child.legal_mask = 0;
                            child.state = node.state;
                            child.prior = net.predict(child.state, 0);
                            leaf_value = child.empirical_value;
                        } else {
                            ++rt.evaluations;
                            if (auto it = kc.eval_cache.find(ch_hash); it != kc.eval_cache.end()) {
                                child.eval = it->second;
                            } else {
                                const size_t cegis_before = kc.cegis_bank.size();
                                child.eval = evaluate_hotloop_candidate(
                                    *base, *cand_fn, kc.spec.abi,
                                    kc.baseline.valid ? &kc.baseline : nullptr,
                                    kc.cegis_bank, eval_cfg);
                                if (kc.cegis_bank.size() > cegis_before) {
                                    ++rt.cegis_rejections;
                                    ++total_cegis_rej;
                                }
                                kc.eval_cache.emplace(ch_hash, child.eval);
                            }
                            child.evaluated = true;
                            if (child.eval.fully_proven) {
                                ++rt.proofs_passed;
                                ++total_smt_proofs;
                                double sp = child.eval.gate4_timed ? std::max(0.25, child.eval.geomean_speedup) : 1.02;
                                child.empirical_value = static_cast<float>(std::log2(sp));
                                if (sp > kc.best_winner.eval.geomean_speedup + 0.015) {
                                    kc.best_winner.actions = child.path;
                                    kc.best_winner.eval = child.eval;
                                    kc.best_winner.winner_mir = brass::to_string(*cand_fn);
                                }
                            } else {
                                child.empirical_value = -0.60f;
                            }

                            child.legal_mask = child.eval.fully_proven
                                ? compute_legal_hotloop_actions(*cand_fn, child.depth)
                                : 0u;
                            auto cf = extract_hotloop_features(*cand_fn);
                            float ratio = (kc.baseline.code_bytes > 0 && child.eval.candidate_code_bytes > 0)
                                ? static_cast<float>(child.eval.candidate_code_bytes) /
                                      static_cast<float>(kc.baseline.code_bytes)
                                : 1.0f;
                            uint32_t lcnt = static_cast<uint32_t>(std::popcount(child.legal_mask));
                            child.state = encode_hotloop_state(
                                cf, child.action_counts, child.depth, cfg.max_depth, ratio, lcnt,
                                child.empirical_value > node.empirical_value + 0.02f);
                            child.prior = net.predict(child.state, child.legal_mask);
                            leaf_value = child.empirical_value;
                        }

                        const int child_idx = static_cast<int>(tree.size());
                        node.children[best_a] = child_idx;
                        tree.push_back(std::move(child));
                        break;
                    }

                    // Backup trajectory values.
                    for (const auto& [nid, act] : traj) {
                        SearchNode& n = tree[static_cast<size_t>(nid)];
                        n.visits += 1;
                        n.value_sum += static_cast<double>(leaf_value);
                        n.edge_visits[act] += 1;
                        n.edge_value_sum[act] += static_cast<double>(leaf_value);
                    }
                }

                // Harvest policy/value/validity samples and sibling ranking pairs into replay buffer.
                for (const SearchNode& n : tree) {
                    if (n.visits == 0 && !n.evaluated) continue;
                    PolicyValueSample s;
                    s.state = n.state;
                    s.legal_mask = n.legal_mask;
                    s.proof_valid = n.eval.fully_proven ? 1.0f : 0.0f;
                    s.has_value_target = n.eval.fully_proven && n.eval.gate4_timed;
                    s.value_target = n.empirical_value;

                    // Softmax-sharpened empirical Q + visit distribution over explored children
                    float total_w = 0.0f;
                    for (size_t a = 0; a < kPolicyOutputs; ++a) {
                        if (n.edge_visits[a] == 0) continue;
                        const float q = static_cast<float>(n.edge_value_sum[a] / static_cast<double>(n.edge_visits[a]));
                        const float w = static_cast<float>(n.edge_visits[a]) * std::exp(std::clamp(q * 2.5f, -4.0f, 4.0f));
                        s.policy_target[a] = w;
                        total_w += w;
                    }
                    if (total_w > 0.0f) {
                        for (float& pt : s.policy_target) pt /= total_w;
                    }
                    replay.add_sample(s);

                    // Collect pairwise ranking comparisons between proven sibling children
                    std::vector<int> proven_kids;
                    for (size_t a = 0; a < kNumActions; ++a) {
                        int cid = n.children[a];
                        if (cid >= 0 && tree[static_cast<size_t>(cid)].eval.fully_proven &&
                            tree[static_cast<size_t>(cid)].eval.gate4_timed) {
                            proven_kids.push_back(cid);
                        }
                    }
                    for (size_t i = 0; i < proven_kids.size(); ++i) {
                        for (size_t j = i + 1; j < proven_kids.size(); ++j) {
                            const SearchNode& a = tree[static_cast<size_t>(proven_kids[i])];
                            const SearchNode& b = tree[static_cast<size_t>(proven_kids[j])];
                            if (std::fabs(a.empirical_value - b.empirical_value) < 0.04f) continue;
                            SiblingRankPair pr;
                            if (a.empirical_value > b.empirical_value) {
                                pr.state_fast = a.state;
                                pr.state_slow = b.state;
                            } else {
                                pr.state_fast = b.state;
                                pr.state_slow = a.state;
                            }
                            replay.add_pair(pr);
                        }
                    }
                }
            }

            // Online replay training on brotensor (Vulkan/CUDA/CPU)
            TrainConfig tcfg;
            tcfg.epochs = 14;
            tcfg.batch_size = 32;
            tcfg.lr = 2.5e-3f * std::pow(0.88f, static_cast<float>(round - 1));
            rt.train = net.train_from_replay(replay, tcfg, rng);

            double log_sp_sum = 0.0;
            uint32_t timed_k = 0;
            for (const auto& kc : kernels) {
                if (!kc.best_winner.actions.empty() && kc.best_winner.eval.fully_proven) {
                    ++rt.proven_winners;
                }
                if (kc.baseline.valid) {
                    log_sp_sum += std::log(std::max(1.0, kc.best_winner.eval.geomean_speedup));
                    ++timed_k;
                }
            }
            rt.geomean_speedup = (timed_k > 0) ? std::exp(log_sp_sum / static_cast<double>(timed_k)) : 1.0;
            history.push_back(rt);

            std::printf("[round %u/%u] evals=%u proofs=%u cegis_rej=%u winners=%u/%zu geomean=%.3fx "
                        "loss(tot=%.4f pol=%.4f val=%.4f vld=%.4f rnk=%.4f) replay=%zu/%zu\n",
                        round, cfg.rounds, rt.evaluations, rt.proofs_passed, rt.cegis_rejections,
                        rt.proven_winners, kernels.size(), rt.geomean_speedup,
                        rt.train.total_loss, rt.train.policy_loss, rt.train.value_loss,
                        rt.train.validity_loss, rt.train.rank_loss,
                        replay.samples.size(), replay.pairs.size());
        }

        // Summarize & emit outputs
        std::vector<HotloopWinnerRecord> winners;
        winners.reserve(kernels.size());
        HotloopRuleSummary summary;
        summary.total_smt_proofs = total_smt_proofs;
        summary.total_cegis_rejections = total_cegis_rej;
        double log_sp = 0.0;
        uint32_t n_timed = 0;

        std::printf("\n=== Proven Hotloop Winners ===\n");
        for (const auto& kc : kernels) {
            const auto& w = kc.best_winner;
            if (!w.actions.empty() && w.eval.fully_proven) ++summary.proven_winners;
            if (kc.baseline.valid) {
                log_sp += std::log(std::max(1.0, w.eval.geomean_speedup));
                ++n_timed;
            }
            std::string act_str;
            for (size_t i = 0; i < w.actions.size(); ++i) {
                if (i > 0) act_str += " -> ";
                act_str += std::string(hotloop_action_name(w.actions[i]));
            }
            if (act_str.empty()) act_str = "Baseline";
            std::printf("  %-28s %-14s sp=%.3fx (N64=%.3fx N4096=%.3fx) [%s]\n",
                        w.name.c_str(), w.origin.c_str(),
                        w.eval.geomean_speedup, w.eval.speedup_n64, w.eval.speedup_n4096,
                        act_str.c_str());
            winners.push_back(w);
        }
        summary.geomean_speedup = (n_timed > 0) ? std::exp(log_sp / static_cast<double>(n_timed)) : 1.0;
        std::printf("Overall geomean speedup: %.3fx (%u/%zu proven winners, %u SMT proofs)\n",
                    summary.geomean_speedup, summary.proven_winners, winners.size(), summary.total_smt_proofs);

        if (!cfg.emit_inc.empty()) {
            write_text_file(cfg.emit_inc, emit_hotloop_rules_inc(winners, summary));
            std::printf("[hotloop-iterator] Wrote %s\n", cfg.emit_inc.c_str());
        }
        if (!cfg.emit_mir.empty()) {
            write_text_file(cfg.emit_mir, emit_hotloop_winners_mir(winners));
            std::printf("[hotloop-iterator] Wrote %s\n", cfg.emit_mir.c_str());
        }
        if (!cfg.report_json.empty()) {
            std::string extra = emit_rounds_json_field(history, dev_str);
            write_text_file(cfg.report_json, emit_hotloop_receipts_json(winners, summary, extra));
            std::printf("[hotloop-iterator] Wrote %s\n", cfg.report_json.c_str());
        }
        if (!cfg.save_model.empty()) {
            if (!net.save_bhli(cfg.save_model)) {
                std::fprintf(stderr, "Failed to save model to %s\n", cfg.save_model.c_str());
                return 1;
            }
            std::printf("[hotloop-iterator] Saved model %s\n", cfg.save_model.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[hotloop-iterator] Fatal: %s\n", e.what());
        return 1;
    }
}
