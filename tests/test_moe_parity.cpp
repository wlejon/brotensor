// CPU↔GPU parity for ops/moe.h (hyper-connections + mixture of experts) and
// the host GGUF quantizers' round trip. The CPU is FP32-only; the GPU runs
// FP32 and FP16 storage (FP16 inputs are rounded once and shared).

#include "parity_helpers.h"

#include <brotensor/ops.h>
#include <brotensor/tensor.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace bt_parity;
using brotensor::Dtype;
using brotensor::Tensor;

namespace {

Tensor rnd(int r, int c, SplitMix64& rng, float scale = 1.0f) {
    Tensor t = Tensor::mat(r, c);
    fill_random(t, rng, scale);
    return t;
}

Tensor q16(const Tensor& t) { return fp16_host_to_f32(to_fp16_host(t)); }

Tensor host_f32(const Tensor& g) {
    Tensor h = download_to_host(g);
    return h.dtype == Dtype::FP16 ? fp16_host_to_f32(h) : h;
}

void run_hyper_norm(int R, int G, int D, bool half, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor X = rnd(R, G * D, rng, 3.0f);
    Tensor g = rnd(G * D, 1, rng);
    Tensor cy, gy;
    brotensor::hyper_norm(X, g, D, 1e-6f, Dtype::FP32, cy);
    brotensor::hyper_norm(X.to(gpu_device()), g.to(gpu_device()), D, 1e-6f, half ? Dtype::FP16 : Dtype::FP32, gy);
    compare_tensors(cy, host_f32(gy), "hyper_norm", half ? 1e-2f : 1e-5f, half ? 1e-2f : 1e-4f);
}

void run_hyper_mix(int R, int S, int D, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor U = q16(rnd(R, S * D, rng, 4.0f)), H = q16(rnd(R, S * D, rng));
    Tensor cy, gy;
    brotensor::hyper_mix(U, H, S, cy);
    brotensor::hyper_mix(to_fp16_gpu(U), to_fp16_gpu(H), S, gy);
    compare_tensors(cy, host_f32(gy), "hyper_mix", 2e-3f, 1e-2f);
}

void run_hyper_inject(int R, int S, int D, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor H = rnd(R, S * D, rng), O = q16(rnd(R, D, rng)), W = rnd(R, S + 3, rng, 2.0f);
    Tensor gH = H.to(gpu_device());
    brotensor::hyper_inject(H, O, W, S);
    brotensor::hyper_inject(gH, to_fp16_gpu(O), W.to(gpu_device()), S);
    compare_tensors(H, host_f32(gH), "hyper_inject", 1e-5f, 1e-4f);
}

void run_ple_gate(int R, int S, int D, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor K = rnd(R, S * D, rng), Q = rnd(R, S * D, rng), V = rnd(R, D, rng);
    Tensor cy, gy;
    brotensor::ple_gate(K, Q, V, S, cy);
    brotensor::ple_gate(K.to(gpu_device()), Q.to(gpu_device()), V.to(gpu_device()), S, gy);
    compare_tensors(cy, host_f32(gy), "ple_gate", 1e-5f, 1e-4f);
}

void run_route(int R, int E, int k, bool normalize, bool shared, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor L = rnd(R, E + (shared ? 1 : 0), rng, 3.0f);
    Tensor ci, cw, gi, gw;
    brotensor::moe_route(L, E, k, normalize, ci, cw);
    brotensor::moe_route(L.to(gpu_device()), E, k, normalize, gi, gw);
    Tensor hi = download_to_host(gi);
    BT_CHECK(hi.rows == ci.rows && hi.cols == ci.cols);
    const int32_t* a = static_cast<const int32_t*>(ci.data);
    const int32_t* b = static_cast<const int32_t*>(hi.data);
    for (int i = 0; i < ci.size(); ++i) BT_CHECK(a[i] == b[i]);
    compare_tensors(cw, download_to_host(gw), "moe_route", 1e-6f, 1e-5f);
}

// W: experts * N rows of K, quantized on the host.
Tensor quant(const Tensor& Wf, Dtype dt) {
    Tensor W = Tensor::empty_on(brotensor::Device::CPU, Wf.rows, Wf.cols, dt);
    if (dt == Dtype::Q4_K) brotensor::quantize_q4k_host(Wf.host_f32(), Wf.rows, Wf.cols, W.host_raw_mut());
    else brotensor::quantize_q8_0_host(Wf.host_f32(), Wf.rows, Wf.cols, W.host_raw_mut());
    return W;
}

void run_moe_linear(Dtype dt, int E, int N, int K, int R, int S, bool per_pair, bool swiglu, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor W = quant(rnd(E * N, K, rng, 0.2f), dt);
    Tensor X = q16(rnd(per_pair ? R * S : R, K, rng));
    std::vector<int32_t> idx(static_cast<std::size_t>(R * S));
    for (auto& e : idx) e = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(E));
    Tensor Idx = Tensor::zeros_on(brotensor::Device::CPU, R, S, Dtype::INT32);
    std::copy(idx.begin(), idx.end(), static_cast<int32_t*>(Idx.host_raw_mut()));
    Tensor cy, gy;
    brotensor::moe_linear(W, E, Idx, X, swiglu, cy);
    brotensor::moe_linear(W.to(gpu_device()), E, Idx.to(gpu_device()), to_fp16_gpu(X), swiglu, gy);
    compare_tensors(cy, host_f32(gy), "moe_linear", 2e-2f, 1e-2f);
}

void run_combine(int R, int S, int D, bool acc, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor Y = rnd(R * S, D, rng), Wt = rnd(R, S, rng), O = rnd(R, D, rng);
    Tensor gO = O.to(gpu_device());
    brotensor::moe_combine(Y, Wt, O, acc);
    brotensor::moe_combine(Y.to(gpu_device()), Wt.to(gpu_device()), gO, acc);
    compare_tensors(O, download_to_host(gO), "moe_combine", 1e-5f, 1e-4f);
}

// Quantize -> dequantize: the relative RMS error a format should reach.
void run_roundtrip(Dtype dt, float max_rel, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor Wf = rnd(16, 512, rng);
    Tensor W = quant(Wf, dt);
    Tensor w16;
    if (dt == Dtype::Q4_K) brotensor::dequant_q4k_to_fp16(W, w16);
    else brotensor::dequant_q8_0_to_fp16(W, w16);
    Tensor back = fp16_host_to_f32(w16);
    double e = 0, s = 0;
    for (int i = 0; i < Wf.size(); ++i) {
        e += (back[i] - Wf[i]) * (back[i] - Wf[i]);
        s += Wf[i] * Wf[i];
    }
    const double rel = std::sqrt(e / s);
    std::printf("    [roundtrip %s] relative RMS error %.4f\n", dt == Dtype::Q4_K ? "Q4_K" : "Q8_0", rel);
    BT_CHECK(rel < max_rel);
}

Tensor ints(int r, int c) { return Tensor::zeros_on(brotensor::Device::CPU, r, c, Dtype::INT32); }

void check_same_ints(const Tensor& c, const Tensor& g, const char* what) {
    Tensor h = download_to_host(g);
    BT_CHECK(h.rows == c.rows && h.cols == c.cols);
    const int32_t* a = static_cast<const int32_t*>(c.data);
    const int32_t* b = static_cast<const int32_t*>(h.data);
    int bad = 0;
    for (int i = 0; i < c.size(); ++i) bad += a[i] != b[i];
    if (bad) std::printf("    [%s] %d of %d indices differ\n", what, bad, c.size());
    BT_CHECK(bad == 0);
}

// `levels` > 0 rounds the scores to that many values, so ties are common.
void run_qsa_select(int R, int G, int ratio, int k, int pos0, int levels, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor S = rnd(R, G, rng, 4.0f);
    float* s = S.host_f32_mut();
    for (int i = 0; i < S.size(); ++i) {
        s[i] = std::fabs(s[i]);
        if (levels > 0) s[i] = std::floor(s[i] * levels / 4.0f);
    }
    Tensor P = ints(1, 1);
    *static_cast<int32_t*>(P.data) = pos0;
    Tensor ci, gi;
    brotensor::qsa_select(S, P, ratio, k, ci);
    brotensor::qsa_select(S.to(gpu_device()), P.to(gpu_device()), ratio, k, gi);
    check_same_ints(ci, gi, "qsa_select");
}

// `runs`: each row lists a prefix of rows then padding, as qsa_select does
// below its budget (whole tiles of padding); else padding scattered.
void run_attn_indexed(int R, int nq, int nkv, int hd, int rows, int n, uint64_t seed, bool runs = false) {
    SplitMix64 rng(seed);
    Tensor Q = q16(rnd(R, nq * hd, rng)), K = q16(rnd(rows, nkv * hd, rng)), V = q16(rnd(rows, nkv * hd, rng));
    Tensor I = ints(R, n);
    auto* ip = static_cast<int32_t*>(I.data);
    for (int i = 0; i < I.size(); ++i) {
        const int v = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(rows + rows / 4));
        const int r = i / n, j = i % n, listed = 1 + (r * 613) % n;
        if (runs) ip[i] = j < listed ? v % rows : -1;
        else ip[i] = (j == 0 || v < rows) ? v % rows : -1;
    }
    Tensor co, go;
    brotensor::attention_indexed(Q, K, V, I, nq, nkv, co);
    brotensor::attention_indexed(to_fp16_gpu(Q), to_fp16_gpu(K), to_fp16_gpu(V), I.to(gpu_device()), nq, nkv, go);
    compare_tensors(co, host_f32(go), "attention_indexed", 2e-3f, 1e-2f);
}

// The device quantizer against the host one: nearly every byte equal, and
// the dequantized weights as close to X.
void run_quantize_gguf(Dtype q, int rows, int cols, bool half, uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor X = rnd(rows, cols, rng, 2.0f);
    if (half) X = q16(X);
    Tensor cq, gq;
    brotensor::quantize_gguf(X, q, cq);
    brotensor::quantize_gguf(half ? to_fp16_gpu(X) : X.to(gpu_device()), q, gq);
    Tensor hq = download_to_host(gq);
    BT_CHECK(hq.bytes() == cq.bytes() && hq.dtype == q);
    const auto* a = static_cast<const uint8_t*>(cq.data);
    const auto* b = static_cast<const uint8_t*>(hq.data);
    std::size_t diff = 0;
    for (std::size_t i = 0; i < cq.bytes(); ++i) diff += a[i] != b[i];
    auto err = [&](const Tensor& W) {
        Tensor w16;
        if (q == Dtype::Q4_K) brotensor::dequant_q4k_to_fp16(W, w16);
        else brotensor::dequant_q8_0_to_fp16(W, w16);
        Tensor back = fp16_host_to_f32(w16);
        const float* x = X.host_f32();
        const float* y = back.host_f32();
        double e = 0, s = 0;
        for (int i = 0; i < X.size(); ++i) {
            e += (y[i] - x[i]) * (y[i] - x[i]);
            s += x[i] * x[i];
        }
        return std::sqrt(e / s);
    };
    const double ec = err(cq), eg = err(hq);
    std::printf("    [quantize_gguf %s] %zu of %zu bytes differ; rel RMS host %.4f device %.4f\n",
                q == Dtype::Q4_K ? "Q4_K" : "Q8_0", diff, cq.bytes(), ec, eg);
    BT_CHECK(diff * 100 <= cq.bytes());
    BT_CHECK(eg <= ec * 1.01 + 1e-4);
}

}  // namespace

BT_PARITY_TEST(quantize_gguf_q4k_f32) { run_quantize_gguf(Dtype::Q4_K, 24, 1024, false, 0x9116ull); }
BT_PARITY_TEST(quantize_gguf_q4k_f16) { run_quantize_gguf(Dtype::Q4_K, 7, 512, true, 0x9117ull); }
BT_PARITY_TEST(quantize_gguf_q8_0) { run_quantize_gguf(Dtype::Q8_0, 9, 320, false, 0x9118ull); }
BT_PARITY_TEST(qsa_select_all_groups) { run_qsa_select(6, 64, 4, 16, 40, 0, 0x9110ull); }
BT_PARITY_TEST(qsa_select_top_k) { run_qsa_select(5, 300, 4, 16, 1000, 0, 0x9111ull); }
BT_PARITY_TEST(qsa_select_ties) { run_qsa_select(4, 300, 4, 16, 1000, 3, 0x9112ull); }
BT_PARITY_TEST(qsa_select_budget_2048) { run_qsa_select(3, 3000, 4, 512, 11990, 0, 0x9113ull); }
BT_PARITY_TEST(attention_indexed_gqa) { run_attn_indexed(3, 8, 2, 64, 200, 70, 0x9114ull); }
BT_PARITY_TEST(attention_indexed_wide) { run_attn_indexed(2, 4, 1, 256, 3000, 2051, 0x9115ull); }
BT_PARITY_TEST(attention_indexed_qwen4) { run_attn_indexed(6, 16, 2, 256, 3000, 2051, 0x9124ull, true); }
BT_PARITY_TEST(attention_indexed_small_head) { run_attn_indexed(4, 6, 3, 32, 500, 300, 0x9125ull, true); }

BT_PARITY_TEST(hyper_norm_f32) { run_hyper_norm(3, 4, 64, false, 0x9100ull); }
BT_PARITY_TEST(hyper_norm_f16_out) { run_hyper_norm(5, 4, 300, true, 0x9101ull); }
BT_PARITY_TEST(hyper_mix_f16) { run_hyper_mix(5, 4, 96, 0x9102ull); }
BT_PARITY_TEST(hyper_inject_mixed) { run_hyper_inject(4, 4, 80, 0x9103ull); }
BT_PARITY_TEST(ple_gate_f32) { run_ple_gate(3, 4, 128, 0x9104ull); }
BT_PARITY_TEST(moe_route_norm_shared) { run_route(6, 16, 3, true, true, 0x9105ull); }
BT_PARITY_TEST(moe_route_256_top8) { run_route(5, 256, 8, true, false, 0x9106ull); }
BT_PARITY_TEST(moe_route_softmax) { run_route(4, 300, 4, false, true, 0x9107ull); }
BT_PARITY_TEST(moe_linear_q8_shared_x) { run_moe_linear(Dtype::Q8_0, 5, 64, 128, 3, 4, false, false, 0x9108ull); }
BT_PARITY_TEST(moe_linear_q8_swiglu) { run_moe_linear(Dtype::Q8_0, 5, 64, 96, 3, 4, false, true, 0x9109ull); }
BT_PARITY_TEST(moe_linear_q4k_per_pair) { run_moe_linear(Dtype::Q4_K, 6, 48, 512, 2, 3, true, false, 0x910aull); }
BT_PARITY_TEST(moe_linear_q4k_swiglu) { run_moe_linear(Dtype::Q4_K, 9, 128, 256, 3, 3, false, true, 0x910bull); }
// 16+ rows: the grouped GEMM where the backend has one (experts past one
// 64-row tile, experts with no rows, N off the 64-column tiles)
BT_PARITY_TEST(moe_linear_grouped_q4k_swiglu) { run_moe_linear(Dtype::Q4_K, 5, 192, 512, 150, 4, false, true, 0x9120ull); }
BT_PARITY_TEST(moe_linear_grouped_q4k_sparse) { run_moe_linear(Dtype::Q4_K, 40, 96, 256, 20, 2, false, false, 0x9121ull); }
BT_PARITY_TEST(moe_linear_grouped_q8_chunks) { run_moe_linear(Dtype::Q8_0, 33, 64, 64, 600, 8, false, true, 0x9123ull); }
BT_PARITY_TEST(moe_linear_grouped_q8_per_pair) { run_moe_linear(Dtype::Q8_0, 9, 80, 96, 33, 9, true, false, 0x9122ull); }
BT_PARITY_TEST(moe_combine_store) { run_combine(4, 9, 70, false, 0x910cull); }
BT_PARITY_TEST(moe_combine_accumulate) { run_combine(3, 3, 64, true, 0x910dull); }
BT_PARITY_TEST(quantize_q8_0_roundtrip) { run_roundtrip(Dtype::Q8_0, 0.01f, 0x910eull); }
BT_PARITY_TEST(quantize_q4k_roundtrip) { run_roundtrip(Dtype::Q4_K, 0.12f, 0x910full); }

int main() { return run_all("moe / hyper-connection cpu/gpu parity"); }
