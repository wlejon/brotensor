// Verification & proof receipt tests for Vulkan trace-JIT kernels and contracts.

#include "../src/jit/spirv_emit.h"
#include "../src/jit/trace_contract.h"
#include "../src/jit/trace_dag.h"
#include "../src/jit/trace_plan.h"

#include <brass/verify/gpu_proof_receipt.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace brotensor;
using namespace brotensor::jit;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void verify_kernel_with_receipt(
    const char* label,
    const brass::target::SpirvKernel& kernel,
    const brass::verify::GpuKernelContract& contract) {
    const spirv::TraceProofResult res = spirv::verify_and_issue_trace_receipt(kernel, contract);
    check(res.proven, std::string(label) + ": SPIR-V proven (" + res.diagnostic + ")");
    check(res.receipt.is_pure_proven(), std::string(label) + ": receipt is pure SMT proven");

    const std::vector<std::uint8_t> bytes = brass::verify::serialize_gpu_proof_receipt(res.receipt);
    check(!bytes.empty(), std::string(label) + ": serialized receipt non-empty");

    brass::verify::GpuProofReceipt decoded;
    check(brass::verify::deserialize_gpu_proof_receipt(bytes, decoded),
          std::string(label) + ": deserialize receipt");

    std::string verr;
    check(brass::verify::verify_gpu_proof_receipt(decoded, kernel.words, contract, &verr, true),
          std::string(label) + ": verify_gpu_proof_receipt valid (" + verr + ")");

    if (!kernel.words.empty()) {
        std::vector<std::uint32_t> tampered_words = kernel.words;
        tampered_words.back() ^= 1u;
        std::string terr;
        check(!brass::verify::verify_gpu_proof_receipt(decoded, tampered_words, contract, &terr, true),
              std::string(label) + ": tampered SPIR-V rejected");
    }
}

void test_fused_elementwise_contracts() {
    std::printf("[test_trace_jit_verify] fused elementwise (scalar + vec4)\n");
    static float dummy[4];
    constexpr int kRows = 4;
    constexpr int kCols = 256;

    TraceDAG dag;
    const int x = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[0], Device::CPU, Dtype::FP32, kRows, kCols);
    const int y = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[1], Device::CPU, Dtype::FP32, kRows, kCols);
    const int b = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[2], Device::CPU, Dtype::FP32, 1, kCols);
    const int add = dag.add_node(TraceOpKind::Add, {x, y}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int silu = dag.add_node(TraceOpKind::SiLU, {add}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int out = dag.add_node(TraceOpKind::Mul, {silu, b}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    dag.nodes()[static_cast<std::size_t>(out)].is_live_at_end = true;

    plan::ElementwisePlan ew;
    check(plan::build_plan(dag, ew), "build_plan elementwise");
    check(ew.vec == 4, "elementwise vec == 4");

    const spirv::Kernels k = spirv::emit_elementwise(dag, ew);
    check(k.vec.has_value(), "emitted elementwise vec4 SPIR-V");

    const auto scalar_contract = spirv::build_elementwise_contract(ew, 1);
    const auto vec_contract = spirv::build_elementwise_contract(ew, ew.vec);

    verify_kernel_with_receipt("ew-scalar", k.scalar, scalar_contract);
    verify_kernel_with_receipt("ew-vec4", *k.vec, vec_contract);

    // Runtime bind contract checks (#4).
    const std::vector<std::uint64_t> out_addrs = {0x10000ULL};
    const std::vector<std::uint64_t> in_addrs = {0x20000ULL, 0x30000ULL, 0x40000ULL};
    const std::vector<std::uint64_t> out_bytes = {
        static_cast<std::uint64_t>(kRows * kCols) * sizeof(float)};
    const std::vector<std::uint64_t> in_bytes = {
        static_cast<std::uint64_t>(kRows * kCols) * sizeof(float),
        static_cast<std::uint64_t>(kRows * kCols) * sizeof(float),
        static_cast<std::uint64_t>(kCols) * sizeof(float)};
    const std::uint32_t valid_slots = static_cast<std::uint32_t>(ew.numel / ew.vec);
    std::string err;

    check(spirv::validate_trace_bind_args(
              vec_contract, out_addrs, in_addrs, out_bytes, in_bytes, &valid_slots, &err),
          "ew bind: aligned and sized buffers pass");

    const std::vector<std::uint64_t> misaligned_out = {0x10004ULL};
    err.clear();
    check(!spirv::validate_trace_bind_args(
              vec_contract, misaligned_out, in_addrs, out_bytes, in_bytes, &valid_slots, &err),
          "ew bind: misaligned vec4 address rejected");

    const std::vector<std::uint64_t> small_out = {128ULL};
    err.clear();
    check(!spirv::validate_trace_bind_args(
              vec_contract, out_addrs, in_addrs, small_out, in_bytes, &valid_slots, &err),
          "ew bind: undersized buffer rejected");

    const std::uint32_t bad_slots = valid_slots + 1u;
    err.clear();
    check(!spirv::validate_trace_bind_args(
              vec_contract, out_addrs, in_addrs, out_bytes, in_bytes, &bad_slots, &err),
          "ew bind: slot_count > max_val rejected");
}

void test_fused_rmsnorm_contracts() {
    std::printf("[test_trace_jit_verify] fused RMSNorm + post-chain (scalar + vec4)\n");
    static float dummy[4];
    constexpr int kRows = 4;
    constexpr int kCols = 256;

    TraceDAG dag;
    const int x = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[0], Device::CPU, Dtype::FP32, kRows, kCols);
    const int g = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[1], Device::CPU, Dtype::FP32, 1, kCols);
    const int norm = dag.add_node(TraceOpKind::RMSNorm, {x, g}, 1e-5f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int out = dag.add_node(TraceOpKind::MulScalar, {norm}, 0.5f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    dag.nodes()[static_cast<std::size_t>(out)].is_live_at_end = true;

    plan::RowNormPlan rn;
    check(plan::build_row_norm_plan(dag, rn), "build_row_norm_plan RMSNorm");
    check(rn.ew.vec == 4, "RMSNorm vec == 4");

    const spirv::Kernels k = spirv::emit_row_norm(dag, rn);
    check(k.vec.has_value(), "emitted RMSNorm vec4 SPIR-V");

    verify_kernel_with_receipt("rmsnorm-scalar", k.scalar, spirv::build_row_norm_contract(rn, 1));
    verify_kernel_with_receipt("rmsnorm-vec4", *k.vec, spirv::build_row_norm_contract(rn, rn.ew.vec));
}

void test_fused_layernorm_contracts() {
    std::printf("[test_trace_jit_verify] fused LayerNorm + pre/post chain (scalar + vec4)\n");
    static float dummy[4];
    constexpr int kRows = 4;
    constexpr int kCols = 256;

    TraceDAG dag;
    const int x = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[0], Device::CPU, Dtype::FP32, kRows, kCols);
    const int res = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[1], Device::CPU, Dtype::FP32, kRows, kCols);
    const int g = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[2], Device::CPU, Dtype::FP32, 1, kCols);
    const int b = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[3], Device::CPU, Dtype::FP32, 1, kCols);
    const int pre = dag.add_node(TraceOpKind::Add, {x, res}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int norm = dag.add_node(TraceOpKind::LayerNorm, {pre, g, b}, 1e-5f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int out = dag.add_node(TraceOpKind::SiLU, {norm}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    dag.nodes()[static_cast<std::size_t>(out)].is_live_at_end = true;

    plan::RowNormPlan rn;
    check(plan::build_row_norm_plan(dag, rn), "build_row_norm_plan LayerNorm");
    check(rn.ew.vec == 4, "LayerNorm vec == 4");

    const spirv::Kernels k = spirv::emit_row_norm(dag, rn);
    check(k.vec.has_value(), "emitted LayerNorm vec4 SPIR-V");

    verify_kernel_with_receipt("layernorm-scalar", k.scalar, spirv::build_row_norm_contract(rn, 1));
    verify_kernel_with_receipt("layernorm-vec4", *k.vec, spirv::build_row_norm_contract(rn, rn.ew.vec));
}

void test_tune_elementwise_verified() {
    std::printf("[test_trace_jit_verify] verified auto-tuner on fused elementwise\n");
    static float dummy[3];
    constexpr int kRows = 4;
    constexpr int kCols = 256;

    TraceDAG dag;
    const int x = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[0], Device::CPU, Dtype::FP32, kRows, kCols);
    const int b = dag.add_node(TraceOpKind::Input, {}, 0.0f, &dummy[1], Device::CPU, Dtype::FP32, 1, kCols);
    const int add = dag.add_node(TraceOpKind::Add, {x, b}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    const int out = dag.add_node(TraceOpKind::SiLU, {add}, 0.0f, nullptr, Device::CPU, Dtype::FP32, kRows, kCols);
    dag.nodes()[static_cast<std::size_t>(out)].is_live_at_end = true;

    plan::ElementwisePlan ew;
    check(plan::build_plan(dag, ew), "tune: build_plan elementwise");
    const spirv::TraceTuneResult tres = spirv::tune_elementwise_spirv_verified(dag, ew, ew.vec);
    check(tres.tuned, "tune: found verified winner (" + tres.diagnostic + ")");
    check(!tres.spirv.words.empty(), "tune: SPIR-V non-empty");
    check(tres.receipt.is_pure_proven(), "tune: receipt is pure SMT proven");
    const auto contract = spirv::build_elementwise_contract(ew, ew.vec);
    std::string verr;
    check(brass::verify::verify_gpu_proof_receipt(tres.receipt, tres.spirv.words, contract, &verr, true),
          "tune: verify_gpu_proof_receipt valid (" + verr + ")");
}

}  // namespace

int main() {
    test_fused_elementwise_contracts();
    test_fused_rmsnorm_contracts();
    test_fused_layernorm_contracts();
    test_tune_elementwise_verified();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_trace_jit_verify: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_trace_jit_verify OK\n");
    return 0;
}
