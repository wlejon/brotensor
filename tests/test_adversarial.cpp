// Adversarial, boundary, NaN/Inf, unaligned-file, and concurrency regression
// tests for brotensor core, CPU ops, safetensors/GGUF loaders, and ThreadPool.

#include <brotensor/detail/cpu/thread_pool.h>
#include <brotensor/gguf.h>
#include <brotensor/ops.h>
#include <brotensor/ops/moe.h>
#include <brotensor/runtime.h>
#include <brotensor/safetensors.h>
#include <brotensor/tensor.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using brotensor::Device;
using brotensor::Dtype;
using brotensor::Tensor;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("  FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

template <typename F>
bool throws_runtime(F&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

std::filesystem::path tmp_file(const char* name) {
    return std::filesystem::temp_directory_path() / name;
}

void remove_quiet(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

void test_tensor_null_and_overflow_guards() {
    std::printf("test_tensor_null_and_overflow_guards\n");
    CHECK(throws_runtime([] { (void)Tensor::from_host_on(Device::CPU, nullptr, 2, 2); }));
    CHECK(throws_runtime([] { (void)Tensor::from_host_fp16_on(Device::CPU, nullptr, 2, 2); }));
    CHECK(throws_runtime([] { (void)Tensor::from_host_bf16_on(Device::CPU, nullptr, 2, 2); }));
    CHECK(throws_runtime([] { (void)Tensor::from_host_int8_on(Device::CPU, nullptr, 2, 2); }));
    CHECK(throws_runtime([] {
        (void)Tensor::from_raw_bytes_on(Device::CPU, nullptr, 2, 2, Dtype::FP32, 16);
    }));
    CHECK(throws_runtime([] { (void)Tensor::view(Device::CPU, nullptr, 2, 2, Dtype::FP32); }));

    // Zero-element view with nullptr is fine.
    Tensor zv = Tensor::view(Device::CPU, nullptr, 0, 4, Dtype::FP32);
    CHECK(zv.empty());
    CHECK(zv.bytes() == 0);

    // copy_to_host / copy_from_host_raw reject null pointers when non-empty.
    Tensor t = Tensor::zeros_on(Device::CPU, 2, 2);
    CHECK(throws_runtime([&] { t.copy_to_host(nullptr); }));
    CHECK(throws_runtime([&] { t.copy_from_host_raw(nullptr, 4); }));
    CHECK(throws_runtime([&] { t.copy_to_host_raw(nullptr, 4); }));

    // Negative / overflowing dtype_storage_bytes.
    CHECK(throws_runtime([] {
        (void)brotensor::dtype_storage_bytes(Dtype::FP32, INT64_MAX);
    }));
    CHECK(throws_runtime([] {
        (void)brotensor::dtype_storage_bytes(Dtype::Q4_K, INT64_MAX - 7);
    }));
}

void test_spatial_and_concat_overflow_guards() {
    std::printf("test_spatial_and_concat_overflow_guards\n");
    Tensor x = Tensor::zeros_on(Device::CPU, 1, 4);
    Tensor y;

    // slice2d signed overflow: h0 + H_out wraps negative if unchecked.
    CHECK(throws_runtime([&] {
        brotensor::slice2d_forward(x, 1, 1, 2, 2, INT_MAX, 0, 1, 1, y);
    }));
    CHECK(throws_runtime([&] {
        brotensor::slice2d_forward(x, 1, 65536, 65536, 1, 0, 0, 1, 1, y);
    }));

    // pad2d signed overflow on H + pad_top + pad_bottom.
    CHECK(throws_runtime([&] {
        brotensor::pad2d_forward(x, 1, 1, 2, 2, INT_MAX, 1, 0, 0, 0, y);
    }));

    // nchw_to_sequence / sequence_to_nchw mismatched shape (previously OOB read).
    CHECK(throws_runtime([&] { brotensor::nchw_to_sequence(x, 4, 4, 4, 4, y); }));
    CHECK(throws_runtime([&] { brotensor::sequence_to_nchw(x, 4, 4, 4, 4, y); }));
    CHECK(throws_runtime([&] { brotensor::nchw_to_sequence(x, 1, 65536, 65536, 1, y); }));

    // concat_batched_rows mismatched row counts.
    Tensor a = Tensor::zeros_on(Device::CPU, 4, 2);
    Tensor b = Tensor::zeros_on(Device::CPU, 1, 2);
    CHECK(throws_runtime([&] { brotensor::concat_batched_rows({&a, &b}, y); }));

    // concat_nchw_channels negative dims / overflow.
    CHECK(throws_runtime([&] { brotensor::concat_nchw_channels({&x}, 1, 2, 2, {-1}, y); }));
    CHECK(throws_runtime([&] { brotensor::concat_nchw_channels({&x}, -1, 2, 2, {1}, y); }));
    Tensor dX;
    CHECK(throws_runtime([&] {
        brotensor::concat_nchw_channels_backward(x, 1, 2, 2, {-1}, {&dX});
    }));
}

void test_matmul_and_gather_and_core_bounds() {
    std::printf("test_matmul_and_gather_and_core_bounds\n");
    Tensor A = Tensor::zeros_on(Device::CPU, 2, 2, Dtype::FP16);
    Tensor B = Tensor::zeros_on(Device::CPU, 2, 2, Dtype::FP16);
    Tensor C = Tensor::zeros_on(Device::CPU, 2, 2, Dtype::FP16);
    // matmul_abt negative dims / negative stride / OOB stride.
    CHECK(throws_runtime([&] {
        brotensor::matmul_abt(A, B, C, 2, 2, 2, 2, 100, 4, 4, nullptr, 0);
    }));
    CHECK(throws_runtime([&] {
        brotensor::matmul_abt(A, B, C, 2, 2, 2, 2, -4, 4, 4, nullptr, 0);
    }));
    CHECK(throws_runtime([&] {
        brotensor::matmul_abt(A, B, C, 1, -1, 2, 2, 4, 4, 4, nullptr, 0);
    }));

    // gather_rows / scatter_rows_add / scatter_rows OOB indices.
    Tensor X = Tensor::zeros_on(Device::CPU, 3, 2);
    Tensor Idx = Tensor::zeros_on(Device::CPU, 2, 1, Dtype::INT32);
    static_cast<int32_t*>(Idx.host_raw_mut())[0] = 0;
    static_cast<int32_t*>(Idx.host_raw_mut())[1] = 3;  // OOB
    Tensor Y;
    CHECK(throws_runtime([&] { brotensor::gather_rows(X, Idx, Y); }));
    CHECK(throws_runtime([&] { brotensor::scatter_rows_add(Tensor::zeros_on(Device::CPU, 2, 2), Idx, 3, Y); }));
    CHECK(throws_runtime([&] { brotensor::scatter_rows(Tensor::zeros_on(Device::CPU, 2, 2), Idx, X); }));
    static_cast<int32_t*>(Idx.host_raw_mut())[1] = -1;  // negative
    CHECK(throws_runtime([&] { brotensor::gather_rows(X, Idx, Y); }));

    // Core CPU op shape guards (previously assert-only or unchecked).
    Tensor W = Tensor::zeros_on(Device::CPU, 3, 4);
    Tensor bias = Tensor::zeros_on(Device::CPU, 3, 1);
    Tensor xShort = Tensor::zeros_on(Device::CPU, 2, 1);
    CHECK(throws_runtime([&] { brotensor::linear_forward(W, bias, xShort, Y); }));
    CHECK(throws_runtime([&] { brotensor::add_inplace(W, xShort); }));
    CHECK(throws_runtime([&] { brotensor::relu_backward(W, xShort, Y); }));
    CHECK(throws_runtime([&] { brotensor::softmax_rows_forward(xShort, Y, 4, 4); }));
    CHECK(throws_runtime([&] { brotensor::add_channel_bias_inplace(xShort, bias, 3, 2); }));
    Tensor m = Tensor::zeros_on(Device::CPU, 3, 4);
    Tensor v = Tensor::zeros_on(Device::CPU, 3, 4);
    CHECK(throws_runtime([&] { brotensor::adam_step(W, W, m, v, 0.01f, 0.9f, 0.999f, 1e-8f, 0); }));
    CHECK(throws_runtime([&] { brotensor::adam_step(W, xShort, m, v, 0.01f, 0.9f, 0.999f, 1e-8f, 1); }));

    // Empty xavier_init must not divide by zero.
    Tensor empty_w;
    uint64_t rng = 12345;
    brotensor::xavier_init(empty_w, rng);
}

void test_nan_inf_strict_weak_ordering() {
    std::printf("test_nan_inf_strict_weak_ordering\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // top_k_rows with k > 64 (triggers std::partial_sort) and lots of NaNs/Infs.
    {
        const int C = 160;
        const int K = 80;
        Tensor X = Tensor::zeros_on(Device::CPU, 2, C);
        float* xp = X.host_f32_mut();
        for (int i = 0; i < 2 * C; ++i) {
            if (i % 5 == 0) xp[i] = qnan;
            else if (i % 7 == 0) xp[i] = pinf;
            else if (i % 11 == 0) xp[i] = ninf;
            else xp[i] = static_cast<float>((i * 37) % 19 - 9);
        }
        Tensor Vals, Idx;
        brotensor::top_k_rows(X, K, Vals, Idx);
        CHECK(Vals.rows == 2 && Vals.cols == K);
        // Non-NaNs must sort ahead of NaNs; top entries must be +Inf.
        CHECK(std::isinf(Vals.at(0, 0)) && Vals.at(0, 0) > 0.0f);
    }

    // sample_logits / sample_logits_into with NaNs and +Inf.
    {
        const int V = 128;
        Tensor L = Tensor::zeros_on(Device::CPU, 3, V);
        float* lp = L.host_f32_mut();
        for (int v = 0; v < V; ++v) {
            lp[0 * V + v] = (v % 3 == 0) ? qnan : static_cast<float>(v) * 0.1f;
            lp[1 * V + v] = (v == 17) ? pinf : ((v % 4 == 0) ? qnan : 0.0f);
            lp[2 * V + v] = qnan;  // all NaN row
        }
        Tensor idx;
        brotensor::sample_logits(L, 1.0f, 32, 0.9f, 42, 0, idx);
        CHECK(idx.rows == 3 && idx.cols == 1);
        const int32_t* ip = static_cast<const int32_t*>(idx.host_raw());
        CHECK(ip[0] >= 0 && ip[0] < V);
        CHECK(ip[1] == 17);
        CHECK(ip[2] >= 0 && ip[2] < V);

        // NaN temperature / top_p must throw.
        CHECK(throws_runtime([&] { brotensor::sample_logits(L, qnan, 10, 0.9f, 1, 0, idx); }));
        CHECK(throws_runtime([&] { brotensor::sample_logits(L, 1.0f, 10, qnan, 1, 0, idx); }));
    }

    // moe_route with NaN logits.
    {
        Tensor L = Tensor::zeros_on(Device::CPU, 2, 16);
        float* lp = L.host_f32_mut();
        for (int i = 0; i < 32; ++i) lp[i] = (i % 2 == 0) ? qnan : static_cast<float>(i);
        Tensor Idx, Wt;
        brotensor::moe_route(L, 16, 4, true, Idx, Wt);
        CHECK(Idx.rows == 2 && Idx.cols == 4);
    }

    // qsa_select with NaN scores, plus negative pos rejection.
    {
        Tensor S = Tensor::zeros_on(Device::CPU, 2, 16);
        float* sp = S.host_f32_mut();
        for (int i = 0; i < 32; ++i) sp[i] = (i % 3 == 0) ? qnan : static_cast<float>(i);
        Tensor Pos = Tensor::zeros_on(Device::CPU, 1, 1, Dtype::INT32);
        *static_cast<int32_t*>(Pos.host_raw_mut()) = 20;
        Tensor Idx;
        brotensor::qsa_select(S, Pos, 2, 4, Idx);
        CHECK(Idx.rows == 2);

        *static_cast<int32_t*>(Pos.host_raw_mut()) = -10;
        CHECK(throws_runtime([&] { brotensor::qsa_select(S, Pos, 2, 4, Idx); }));
    }

    // attention_indexed OOB index guard and all-masked (-1) row.
    {
        Tensor Q = Tensor::zeros_on(Device::CPU, 1, 4);
        Tensor K = Tensor::zeros_on(Device::CPU, 2, 4);
        Tensor V = Tensor::zeros_on(Device::CPU, 2, 4);
        Tensor Idx = Tensor::zeros_on(Device::CPU, 1, 2, Dtype::INT32);
        auto* ip = static_cast<int32_t*>(Idx.host_raw_mut());
        ip[0] = -1;
        ip[1] = -1;
        Tensor O;
        brotensor::attention_indexed(Q, K, V, Idx, 1, 1, O);
        for (int c = 0; c < 4; ++c) CHECK(std::isfinite(O.at(0, c)) && O.at(0, c) == 0.0f);

        ip[0] = 5;  // OOB (>= K.rows)
        CHECK(throws_runtime([&] { brotensor::attention_indexed(Q, K, V, Idx, 1, 1, O); }));
    }
}

void test_unaligned_safetensors_and_corrupt_gguf() {
    std::printf("test_unaligned_safetensors_and_corrupt_gguf\n");
    // Unaligned safetensors payload: header size % 4 == 1 AND a 1-byte U8
    // tensor before F32, F16, and BF16 tensors.
    const std::string hdr =
        "{\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},"
        "\"f\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[1,9]},"
        "\"h\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[9,13]},"
        "\"bf\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[13,17]}}";
    std::vector<uint8_t> payload(17, 0);
    payload[0] = 0x7F;
    const float fv[2] = {1.5f, -3.25f};
    std::memcpy(payload.data() + 1, fv, 8);
    const uint16_t hv[2] = {brotensor::fp32_to_fp16_bits(2.0f), brotensor::fp32_to_fp16_bits(-4.0f)};
    std::memcpy(payload.data() + 9, hv, 4);
    const uint16_t bfv[2] = {brotensor::fp32_to_bf16_bits(3.0f), brotensor::fp32_to_bf16_bits(-5.0f)};
    std::memcpy(payload.data() + 13, bfv, 4);

    const auto sp = tmp_file("brotensor_adv_unaligned.safetensors");
    {
        std::ofstream os(sp, std::ios::binary | std::ios::trunc);
        uint64_t hlen = hdr.size();
        os.write(reinterpret_cast<const char*>(&hlen), 8);
        os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        os.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    {
        auto f = brotensor::safetensors::File::open(sp.string());
        Tensor tf, th, tbf, tf16;
        brotensor::safetensors::upload(f.get("f"), 2, 1, tf);
        CHECK(tf.at(0, 0) == 1.5f && tf.at(1, 0) == -3.25f);
        brotensor::safetensors::upload_fp16(f.get("f"), 2, 1, tf16);
        CHECK(brotensor::fp16_bits_to_fp32(tf16.host_fp16()[0]) == 1.5f);
        brotensor::safetensors::upload_as(f.get("h"), 2, 1, Dtype::FP32, th);
        CHECK(th.at(0, 0) == 2.0f && th.at(1, 0) == -4.0f);
        brotensor::safetensors::upload_as(f.get("bf"), 2, 1, Dtype::FP32, tbf);
        CHECK(tbf.at(0, 0) == 3.0f && tbf.at(1, 0) == -5.0f);
    }
    remove_quiet(sp);

    // Corrupt GGUF with huge array length in metadata (tests min_value_bytes guard).
    const auto gp = tmp_file("brotensor_adv_corrupt.gguf");
    {
        std::vector<uint8_t> buf;
        auto push_u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
        };
        auto push_u64 = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
        };
        push_u32(0x46554747u);  // GGUF
        push_u32(3);            // version
        push_u64(0);            // tensor_count
        push_u64(1);            // meta_count
        push_u64(1);            // key len = 1
        buf.push_back('k');
        push_u32(9);            // ValueType::Array
        push_u32(8);            // elem type = String (min 8 bytes each)
        push_u64(1000000);      // bogus length way larger than remaining file
        for (int i = 0; i < 64; ++i) buf.push_back(0);
        std::ofstream os(gp, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    CHECK(throws_runtime([&] { (void)brotensor::gguf::File::open(gp.string()); }));
    remove_quiet(gp);
}

void test_thread_pool_concurrent_and_exception() {
    std::printf("test_thread_pool_concurrent_and_exception\n");
    // Four external threads concurrently invoke parallel_for (exercises busy_
    // lock-free fallback under TSan).
    constexpr int kThreads = 4;
    constexpr int kIters = 50;
    constexpr std::size_t kN = 1024;
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < kIters; ++iter) {
                std::vector<std::atomic<int>> hits(kN);
                for (auto& h : hits) h.store(0, std::memory_order_relaxed);
                brotensor::detail::cpu::parallel_for(kN, [&](std::size_t i) {
                    hits[i].fetch_add(1 + t, std::memory_order_relaxed);
                });
                for (std::size_t i = 0; i < kN; ++i) {
                    if (hits[i].load(std::memory_order_relaxed) != 1 + t) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(bad.load() == 0);

    // Exception thrown inside parallel_for must still join workers cleanly
    // before unwinding the stack closure (no stack UAF under ASan).
    bool caught = false;
    try {
        int stack_sentinel = 1234;
        brotensor::detail::cpu::parallel_for(256, [&](std::size_t i) {
            if (i == 0 && stack_sentinel == 1234) {
                throw std::runtime_error("intentional test throw");
            }
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);

    // Pool remains usable after an exception.
    std::atomic<int> sum{0};
    brotensor::detail::cpu::parallel_for(128, [&](std::size_t) {
        sum.fetch_add(1, std::memory_order_relaxed);
    });
    CHECK(sum.load() == 128);
}

}  // namespace

int main() {
    brotensor::DeviceScope scope(Device::CPU);
    test_tensor_null_and_overflow_guards();
    test_spatial_and_concat_overflow_guards();
    test_matmul_and_gather_and_core_bounds();
    test_nan_inf_strict_weak_ordering();
    test_unaligned_safetensors_and_corrupt_gguf();
    test_thread_pool_concurrent_and_exception();

    if (g_failures == 0) {
        std::printf("\nall brotensor adversarial tests passed\n");
        return 0;
    }
    std::printf("\n%d failure(s)\n", g_failures);
    return 1;
}
