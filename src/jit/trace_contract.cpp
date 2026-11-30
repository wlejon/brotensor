#include "trace_contract.h"
#include "gpu_mir_emit_detail.h"

#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/verify/gpu_verified_tuner.hpp>

#include <algorithm>
#include <sstream>
#include <vector>

namespace brotensor::jit::spirv {

namespace {

std::uint64_t buffer_byte_size_for(const plan::ElementwisePlan& ew, const plan::BufferSpec& s) {
    const std::uint64_t eb = static_cast<std::uint64_t>(std::max(1, plan::elem_bytes(s.dtype)));
    switch (s.bcast) {
        case BroadcastKind::Scalar:
            return eb;
        case BroadcastKind::Row:
            return static_cast<std::uint64_t>(std::max(1, ew.cols)) * eb;
        case BroadcastKind::Col:
            return static_cast<std::uint64_t>(std::max(1, ew.rows)) * eb;
        case BroadcastKind::Full:
        default:
            return static_cast<std::uint64_t>(std::max<std::int64_t>(1, ew.numel)) * eb;
    }
}

std::uint32_t buffer_align_for(const plan::BufferSpec& s, int lanes) {
    const std::uint32_t eb = static_cast<std::uint32_t>(std::max(1, plan::elem_bytes(s.dtype)));
    const std::uint32_t eff_lanes =
        (s.bcast == BroadcastKind::Full || s.bcast == BroadcastKind::Row)
            ? static_cast<std::uint32_t>(std::max(1, lanes))
            : 1u;
    return eb * eff_lanes;
}

}  // namespace

brass::verify::GpuKernelContract build_elementwise_contract(
    const plan::ElementwisePlan& plan,
    int lanes) {
    brass::verify::GpuKernelContract contract;
    contract.local_size_x = kEwBlock;
    contract.local_size_y = 1;
    contract.local_size_z = 1;

    const std::uint32_t n_out = static_cast<std::uint32_t>(plan.outputs.size());
    const std::uint32_t n_in = static_cast<std::uint32_t>(plan.inputs.size());
    const std::uint32_t n_idx = n_out + n_in;
    const std::uint32_t lane_u32 = static_cast<std::uint32_t>(std::max(1, lanes));

    for (std::uint32_t m = 0; m < n_out; ++m) {
        const plan::BufferSpec& s = plan.outputs[m];
        const std::uint32_t eb = static_cast<std::uint32_t>(std::max(1, plan::elem_bytes(s.dtype)));
        brass::verify::GpuBufferSpec spec;
        spec.param_index = m;
        spec.length_param_index = static_cast<std::int32_t>(n_idx);
        spec.elem_bytes = eb;
        spec.elem_scale = lane_u32;
        spec.base_alignment = eb * lane_u32;
        contract.buffers.push_back(spec);
    }

    for (std::uint32_t k = 0; k < n_in; ++k) {
        const plan::BufferSpec& s = plan.inputs[k];
        const std::uint32_t eb = static_cast<std::uint32_t>(std::max(1, plan::elem_bytes(s.dtype)));
        brass::verify::GpuBufferSpec spec;
        spec.param_index = n_out + k;
        spec.elem_bytes = eb;
        spec.base_alignment = buffer_align_for(s, lanes);
        if (s.bcast == BroadcastKind::Full) {
            spec.length_param_index = static_cast<std::int32_t>(n_idx);
            spec.elem_scale = lane_u32;
        } else {
            spec.static_byte_size = buffer_byte_size_for(plan, s);
        }
        contract.buffers.push_back(spec);
    }

    const std::uint64_t max_slots =
        static_cast<std::uint64_t>(std::max<std::int64_t>(1, plan.numel / std::max(1, lanes)));
    brass::verify::GpuParamConstraint n_bound;
    n_bound.param_index = n_idx;
    n_bound.min_val = 1;
    n_bound.max_val = max_slots;
    contract.param_constraints.push_back(n_bound);
    return contract;
}

brass::verify::GpuKernelContract build_row_norm_contract(
    const plan::RowNormPlan& plan,
    int lanes) {
    const plan::ElementwisePlan& ew = plan.ew;
    int tpr = 0;
    int rpb = 0;
    plan::row_norm_geometry(ew.cols, ew.rows, std::max(1, lanes), tpr, rpb);

    brass::verify::GpuKernelContract contract;
    contract.local_size_x = static_cast<std::uint32_t>(std::max(1, tpr * rpb));
    contract.local_size_y = 1;
    contract.local_size_z = 1;

    const std::uint32_t n_out = static_cast<std::uint32_t>(ew.outputs.size());
    const std::uint32_t n_in = static_cast<std::uint32_t>(ew.inputs.size());
    const std::uint32_t lane_u32 = static_cast<std::uint32_t>(std::max(1, lanes));

    for (std::uint32_t m = 0; m < n_out; ++m) {
        const plan::BufferSpec& s = ew.outputs[m];
        const std::uint32_t eb = static_cast<std::uint32_t>(std::max(1, plan::elem_bytes(s.dtype)));
        brass::verify::GpuBufferSpec spec;
        spec.param_index = m;
        spec.static_byte_size = static_cast<std::uint64_t>(std::max(1, ew.rows)) *
                                static_cast<std::uint64_t>(std::max(1, ew.cols)) * eb;
        spec.elem_bytes = eb;
        spec.base_alignment = eb * lane_u32;
        contract.buffers.push_back(spec);
    }

    for (std::uint32_t k = 0; k < n_in; ++k) {
        const plan::BufferSpec& s = ew.inputs[k];
        const std::uint32_t eb = static_cast<std::uint32_t>(std::max(1, plan::elem_bytes(s.dtype)));
        brass::verify::GpuBufferSpec spec;
        spec.param_index = n_out + k;
        spec.static_byte_size = buffer_byte_size_for(ew, s);
        spec.elem_bytes = eb;
        spec.base_alignment = buffer_align_for(s, lanes);
        contract.buffers.push_back(spec);
    }

    return contract;
}

TraceProofResult verify_and_issue_trace_receipt(
    const brass::target::SpirvKernel& kernel,
    const brass::verify::GpuKernelContract& contract) {
    TraceProofResult out;
    if (kernel.words.empty()) {
        out.diagnostic = "empty SPIR-V module";
        return out;
    }

    brass::spirv::Module spv_mod;
    std::string parse_err;
    if (!brass::spirv::parse_binary(kernel.words, spv_mod, &parse_err)) {
        out.diagnostic = parse_err.empty() ? "failed to parse SPIR-V binary" : parse_err;
        return out;
    }

    const brass::verify::GpuProverOptions opts = contract.to_prover_options(
        /*loop_unroll_bound=*/2, /*max_sat_conflicts=*/4000);
    const auto mem = brass::verify::verify_spirv_memory_safety(spv_mod, opts);
    const auto bar = brass::verify::verify_spirv_barrier_uniformity(spv_mod, opts);

    if (mem.is_safe() && bar.is_uniform()) {
        out.proven = true;
        out.receipt = brass::verify::issue_gpu_proof_receipt(
            kernel.words, contract, mem, bar, brass::HardeningTier::PureSmtZeroOverhead, 0);
        out.diagnostic = "verified via SPIR-V SMT prover";
        return out;
    }

    std::ostringstream oss;
    if (!mem.is_safe()) {
        if (!mem.violations.empty() && !mem.violations.front().description.empty()) {
            oss << mem.violations.front().description;
        } else if (!mem.diagnostic.empty()) {
            oss << mem.diagnostic;
        } else {
            oss << "SPIR-V memory safety check did not prove safety";
        }
    }
    if (!bar.is_uniform()) {
        if (oss.tellp() > 0) oss << "; ";
        if (!bar.divergences.empty() && !bar.divergences.front().description.empty()) {
            oss << bar.divergences.front().description;
        } else if (!bar.diagnostic.empty()) {
            oss << bar.diagnostic;
        } else {
            oss << "SPIR-V barrier uniformity check failed";
        }
    }
    out.diagnostic = oss.str();
    return out;
}

TraceTuneResult tune_elementwise_spirv_verified(
    const TraceDAG& dag,
    const plan::ElementwisePlan& plan,
    int lanes) {
    TraceTuneResult out;
    const brass::verify::GpuKernelContract contract = build_elementwise_contract(plan, lanes);
    brass::Module mod("mod_trace_tune");
    const char* name = (lanes > 1) ? kEntryVec : kEntryScalar;
    brass::Function* ref_fn = gpu_mir::build_elementwise_fn(mod, dag, plan, lanes, name, /*optimize=*/false);
    if (!ref_fn) {
        out.diagnostic = "failed to build reference elementwise MIR";
        return out;
    }

    brass::GpuOptOptions base_opts;
    base_opts.opt_level = 1;
    base_opts.enable_fma = true;

    brass::GpuOptOptions pg_opts;
    pg_opts.opt_level = 2;
    pg_opts.enable_fma = true;
    pg_opts.enable_small_loop_unroll = true;
    pg_opts.enable_load_coalesce = true;
    pg_opts.enable_proof_guided_opt = true;
    pg_opts.contract = &contract;

    brass::GpuOptOptions super_opts = pg_opts;
    super_opts.enable_gpu_superopt = true;

    const std::vector<brass::verify::GpuTuneCandidate> candidates = {
        {"baseline-o1", base_opts, {}},
        {"proof-guided-coalesce", pg_opts, {}},
        {"proof-guided-superopt", super_opts, {}},
    };

    brass::verify::GpuTuneOptions tune_opts;
    tune_opts.spirv_opts.stage = brass::target::SpirvStage::Compute;
    tune_opts.spirv_opts.local_size_x = kEwBlock;
    tune_opts.loop_unroll_bound = 2;
    tune_opts.max_sat_conflicts = 4000;
    tune_opts.check_mir_equivalence = true;

    const brass::verify::GpuTuneResult tres =
        brass::verify::tune_gpu_kernel_verified(*ref_fn, contract, candidates, tune_opts);
    if (!tres.found) {
        out.diagnostic = "no candidate satisfied verified auto-tuning gate";
        return out;
    }
    out.tuned = true;
    out.spirv = std::move(tres.best_spirv);
    out.receipt = tres.best_receipt;
    out.winning_candidate = tres.best_name;
    out.winning_cost = tres.best_cost;
    out.diagnostic = "tuned winning candidate '" + out.winning_candidate + "'";
    return out;
}

bool validate_trace_bind_args(
    const brass::verify::GpuKernelContract& contract,
    std::span<const std::uint64_t> out_addrs,
    std::span<const std::uint64_t> in_addrs,
    std::span<const std::uint64_t> out_bytes,
    std::span<const std::uint64_t> in_bytes,
    const std::uint32_t* slot_count,
    std::string* err_out) {
    if (out_addrs.size() != out_bytes.size() || in_addrs.size() != in_bytes.size()) {
        if (err_out) *err_out = "mismatched address/byte-size span lengths for trace bind";
        return false;
    }
    std::vector<brass::verify::GpuDispatchArg> args;
    args.reserve(out_addrs.size() + in_addrs.size() + (slot_count ? 1u : 0u));
    for (std::size_t i = 0; i < out_addrs.size(); ++i) {
        args.push_back(brass::verify::GpuDispatchArg::buffer(out_bytes[i], out_addrs[i]));
    }
    for (std::size_t i = 0; i < in_addrs.size(); ++i) {
        args.push_back(brass::verify::GpuDispatchArg::buffer(in_bytes[i], in_addrs[i]));
    }
    if (slot_count) {
        args.push_back(brass::verify::GpuDispatchArg::scalar(static_cast<std::uint64_t>(*slot_count)));
    }
    return brass::verify::validate_gpu_dispatch_contract(contract, args, err_out);
}

}  // namespace brotensor::jit::spirv
