#pragma once

// Synthesizes brass GpuKernelContract descriptors for Vulkan trace-JIT kernels
// (ElementwisePlan and RowNormPlan), formally verifies emitted SPIR-V against
// those contracts to issue GpuProofReceipts, and validates runtime bind args.

#include "spirv_emit.h"

#include <brass/verify/gpu_kernel_prover.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>

#include <cstdint>
#include <span>
#include <string>

namespace brotensor::jit::spirv {

struct TraceProofResult {
    bool proven = false;
    brass::verify::GpuProofReceipt receipt;
    std::string diagnostic;
};

struct TraceTuneResult {
    bool tuned = false;
    brass::target::SpirvKernel spirv;
    brass::verify::GpuProofReceipt receipt;
    std::string winning_candidate;
    double winning_cost = 0.0;
    std::string diagnostic;
};

brass::verify::GpuKernelContract build_elementwise_contract(
    const plan::ElementwisePlan& plan,
    int lanes);

brass::verify::GpuKernelContract build_row_norm_contract(
    const plan::RowNormPlan& plan,
    int lanes);

TraceProofResult verify_and_issue_trace_receipt(
    const brass::target::SpirvKernel& kernel,
    const brass::verify::GpuKernelContract& contract);

TraceTuneResult tune_elementwise_spirv_verified(
    const TraceDAG& dag,
    const plan::ElementwisePlan& plan,
    int lanes);

bool validate_trace_bind_args(
    const brass::verify::GpuKernelContract& contract,
    std::span<const uint64_t> out_addrs,
    std::span<const uint64_t> in_addrs,
    std::span<const uint64_t> out_bytes,
    std::span<const uint64_t> in_bytes,
    const uint32_t* slot_count,
    std::string* err_out = nullptr);

}  // namespace brotensor::jit::spirv
