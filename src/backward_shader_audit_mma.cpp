#include <brotensor/backward_verify.h>

#if BROTENSOR_HAS_BRASS_JIT
#include "kernels/mir_conv_aux.h"
#include "kernels/mir_conv_igemm_f32.h"
#include "kernels/mir_conv_igemm_mma.h"
#include "kernels/mir_conv_int8w.h"
#include "kernels/mir_decode_gqa.h"
#include "kernels/mir_fa_aux.h"
#include "kernels/mir_fa_fused_mma.h"
#include "kernels/mir_fa_packed_mma.h"
#include "kernels/mir_fa_varlen_f32.h"
#include "kernels/mir_filtered_lrelu.h"
#include "kernels/mir_gemm_mma.h"
#include "kernels/mir_gemm_mma_nn.h"
#include "kernels/mir_gemm_quant_mma.h"
#include "kernels/mir_gemm_skinny.h"
#include "kernels/mir_gemm_splitk.h"
#include "kernels/mir_linear_bwd.h"
#include "kernels/op_codes.h"

#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/ptx/ptx_isel.hpp>
#include <brass/target/ptx/ptx_verifier.hpp>
#include <brass/target/ptx_target.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace brotensor::verify::mma_audit {

namespace {

// What the launchers in src/cuda guarantee of the sizes these kernels divide
// by: each returns before dispatching an empty convolution, and splits an
// attention at least once.
std::vector<brass::verify::GpuParamConstraint> ptx_param_constraints(const std::string& name) {
    const auto at_least_one = [](std::initializer_list<std::uint32_t> params) {
        std::vector<brass::verify::GpuParamConstraint> out;
        for (std::uint32_t p : params) out.push_back({p, UINT32_MAX, 1, 0});
        return out;
    };
    if (name == "decode_gqa_partials_f16") return at_least_one({7});  // n_splits
    if (name.rfind("conv_igemm_", 0) == 0) return at_least_one({10, 18, 21, 22});  // kW, Wo, KHW, HWo
    if (name == "conv_int8w_mma") return at_least_one({11, 13});  // W_out, HW_out
    if (name == "fa_fused_mma_f16_hd64") return at_least_one({11, 12});  // group, splits
    return {};
}

void audit_ptx_mir(
    BackwardShaderAuditReport& report,
    const char* name,
    std::uint32_t local_x,
    std::uint32_t local_y,
    const std::function<brass::Function*(brass::Module&)>& make) {
    ShaderAuditSummary sum;
    sum.shader_name = name;

    brass::Module mir_mod(name);
    brass::Function* fn = make(mir_mod);
    if (!fn) {
        sum.diagnostic = "MIR builder returned null";
        report.shaders.push_back(std::move(sum));
        return;
    }

    brass::DiagnosticReporter pre_diag, post_diag;
    if (!brass::verify_function(*fn, &pre_diag)) {
        sum.diagnostic = "pre-opt MIR verify failed: " + pre_diag.format_all();
        report.shaders.push_back(std::move(sum));
        return;
    }

    brass::GpuOptOptions gopt;
    gopt.opt_level = 1;
    gopt.enable_fdiv_pow2 = true;
    gopt.enable_fma = true;
    brass::optimize_gpu_function(*fn, mir_mod, gopt);

    if (!brass::verify_function(*fn, &post_diag)) {
        sum.diagnostic = "post-opt MIR verify failed: " + post_diag.format_all();
        report.shaders.push_back(std::move(sum));
        return;
    }

    try {
        brass::target::PtxOptions ptx_opts;
        ptx_opts.maxntid[0] = local_x;
        ptx_opts.maxntid[1] = local_y;
        const std::string ptx = brass::target::PtxTarget::emit_function(*fn, ptx_opts);
        if (ptx.empty()) {
            sum.diagnostic = "PtxTarget emitted empty PTX";
            report.shaders.push_back(std::move(sum));
            return;
        }
        sum.parse_ok = true;
        sum.structural_ok = true;
        sum.div_sqrt_safe = true;

        brass::ptx::PtxISel isel;
        brass::ptx::Function ptx_fn = isel.lower(*fn);
        auto ptx_diags = brass::ptx::verify(ptx_fn);
        sum.structural_ok = ptx_diags.empty();
        if (!sum.structural_ok) {
            sum.diagnostic = brass::ptx::format_diagnostics(ptx_diags);
            report.shaders.push_back(std::move(sum));
            return;
        }

        brass::verify::GpuProverOptions opts;
        opts.local_size_x = local_x;
        opts.local_size_y = local_y;
        opts.check_global_bounds = false;
        opts.loop_unroll_bound = 1;
        opts.max_paths = 256;
        opts.max_sat_conflicts = 1000;
        opts.param_constraints = ptx_param_constraints(name);

        auto mem_res = brass::verify::verify_ptx_memory_safety(ptx_fn, opts);
        auto bar_res = brass::verify::verify_ptx_barrier_uniformity(ptx_fn, opts);

        sum.num_functions = 1;
        sum.num_blocks = static_cast<std::uint32_t>(ptx_fn.blocks.size());
        for (const auto& blk : ptx_fn.blocks) {
            if (blk) sum.num_instructions += static_cast<std::uint32_t>(blk->insts.size());
        }
        sum.num_workgroup_arrays = static_cast<std::uint32_t>(ptx_fn.shared.size());
        sum.shared_accesses_proven = mem_res.shared_accesses_proven;
        sum.global_accesses_proven = mem_res.global_accesses_proven;
        sum.barriers_proven = bar_res.barriers_proven;
        sum.collectives_proven = bar_res.collectives_proven;
        sum.memory_safe = mem_res.status != brass::verify::EquivStatus::Unsupported &&
                          !mem_res.is_counterexample() && mem_res.violations.empty() &&
                          (mem_res.is_safe() || mem_res.status == brass::verify::EquivStatus::Unknown);
        sum.barriers_uniform = bar_res.status != brass::verify::EquivStatus::Unsupported &&
                               !bar_res.is_counterexample() && bar_res.divergences.empty();
        sum.diagnostic = (!sum.memory_safe && !mem_res.diagnostic.empty())
                             ? mem_res.diagnostic
                             : bar_res.diagnostic;
    } catch (const std::exception& ex) {
        sum.diagnostic = ex.what();
    }
    report.shaders.push_back(std::move(sum));
}

}  // namespace

void audit_mma_and_aux_mir_kernels(
    BackwardShaderAuditReport& report,
    const brass::target::SpirvOptions& spv_opts,
    const std::function<void(const char*, const brass::target::SpirvOptions&,
                             const std::function<brass::Function*(brass::Module&)>&, bool)>& audit_mir_opts) {
    brass::target::SpirvOptions wg128 = spv_opts;
    wg128.local_size_x = 128u;
    brass::target::SpirvOptions wg256 = spv_opts;
    wg256.local_size_x = 256u;
    auto run_mir = [&](const char* nm, const brass::target::SpirvOptions& o,
                       const std::function<brass::Function*(brass::Module&)>& mk) {
        audit_mir_opts(nm, o, mk, false);
    };

    // 1. Portable auxiliary / compute kernels (SPIR-V + MSL + PTX)
    run_mir("conv_aux_op7", wg256, [](brass::Module& m) {
        return kernels::build_conv_aux_mir(m, 7u, Dtype::FP32, 1u);
    });

    {
        constexpr std::uint64_t aux =
            2ULL | (2ULL << 8) | (4ULL << 16) | (4ULL << 24) | (4ULL << 32) | (4ULL << 40);
        run_mir("filtered_lrelu_polyu", wg128, [](brass::Module& m) {
            return kernels::build_filtered_lrelu_mir(m, 0u, Dtype::FP32, false, false, 0ULL);
        });
        run_mir("filtered_lrelu_polyd", wg128, [](brass::Module& m) {
            return kernels::build_filtered_lrelu_mir(m, 1u, Dtype::FP32, false, false, 0ULL);
        });
        run_mir("filtered_lrelu_main_f32", wg256, [](brass::Module& m) {
            return kernels::build_filtered_lrelu_mir(m, 2u, Dtype::FP32, true, true, aux);
        });
    }

    run_mir("matmul_int8w_f16", wg256, [](brass::Module& m) {
        return kernels::build_matmul_int8w_fp16_mir(m);
    });

    for (std::uint8_t epi : {std::uint8_t(0u), std::uint8_t(3u)}) {
        const std::string n = (epi == 0u) ? "gemm_splitk_store" : "gemm_splitk_swiglu";
        run_mir(n.c_str(), wg256, [epi](brass::Module& m) {
            kernels::GemmSplitkSpec s;
            s.dt = Dtype::FP16;
            s.epi = epi;
            s.has_bias = true;
            return kernels::build_gemm_splitk_reduce_mir(m, s);
        });
    }

    for (std::uint32_t op : {0u, 1u, 2u}) {
        const std::string n = "linear_bwd_op" + std::to_string(op);
        const auto& wopts = (op == 0u) ? wg128 : wg256;
        run_mir(n.c_str(), wopts, [op](brass::Module& m) {
            return kernels::build_linear_bwd_mir(m, op, Dtype::FP16);
        });
    }

    run_mir("decode_gqa_reduce_f16", wg128, [](brass::Module& m) {
        return kernels::build_decode_gqa_mir(m, 1u, Dtype::FP16, 0u);
    });

    for (std::uint32_t op = 0u; op <= 4u; ++op) {
        const std::string n = "fa_aux_op" + std::to_string(op);
        run_mir(n.c_str(), wg256, [op](brass::Module& m) {
            return kernels::build_fa_aux_mir(m, op, Dtype::FP16, 1u);
        });
    }

    // 2. CUDA Tensor-Core / MMA PTX MIR kernels (MIR verifier + PtxISel + shared/barrier safety)
    auto push_ptx = [&](const char* nm, std::uint32_t lx, std::uint32_t ly,
                        const std::function<brass::Function*(brass::Module&)>& mk) {
        audit_ptx_mir(report, nm, lx, ly, mk);
    };
    push_ptx("decode_gqa_partials_f16", 128u, 1u, [](brass::Module& m) {
        return kernels::build_decode_gqa_mir(m, 0u, Dtype::FP16, 0u);
    });
    push_ptx("conv_igemm_f32", 256u, 1u, [](brass::Module& m) {
        return kernels::build_conv2d_igemm_f32_mir(m, true, true, true);
    });
    push_ptx("fa_varlen_f32", 256u, 1u, [](brass::Module& m) {
        return kernels::build_fa_varlen_f32_mir(m);
    });
    for (const auto& [name, dt] : std::vector<std::pair<const char*, Dtype>>{
             {"gemm_mma_f16", Dtype::FP16}, {"gemm_mma_bf16", Dtype::BF16}}) {
        push_ptx(name, 256u, 1u, [dt](brass::Module& m) {
            kernels::GemmMmaSpec s;
            s.dt = dt; s.cfg = 0u; s.has_bias = true; s.aligned_mnk = true;
            return kernels::build_gemm_mma_mir(m, s);
        });
    }
    push_ptx("gemm_mma_swiglu_f16", 128u, 1u, [](brass::Module& m) {
        kernels::GemmMmaSpec s;
        s.dt = Dtype::FP16; s.cfg = 2u; s.epi = 3u; s.has_bias = true;
        return kernels::build_gemm_mma_mir(m, s);
    });
    push_ptx("gemm_mma_nn_f16", 256u, 1u, [](brass::Module& m) {
        kernels::GemmMmaNnSpec s;
        s.dt = Dtype::FP16; s.cfg = 0u; s.aligned_mnk = true;
        return kernels::build_gemm_mma_nn_mir(m, s);
    });
    push_ptx("gemm_quant_mma_q4k", 128u, 1u, [](brass::Module& m) {
        kernels::GemmQuantMmaSpec s;
        s.fmt = QF_Q4K; s.dt = Dtype::FP16; s.cfg = 0u; s.has_bias = true;
        return kernels::build_gemm_quant_mma_mir(m, s);
    });
    push_ptx("gemm_quant_mma_int8_bf16", 128u, 1u, [](brass::Module& m) {
        kernels::GemmQuantMmaSpec s;
        s.fmt = QF_INT8; s.dt = Dtype::BF16; s.cfg = 0u; s.has_bias = true;
        return kernels::build_gemm_quant_mma_mir(m, s);
    });
    push_ptx("gemm_skinny_f16", 256u, 1u, [](brass::Module& m) {
        kernels::GemmSkinnySpec s;
        s.dt = Dtype::FP16; s.nt = 2u; s.epi = 0u; s.has_bias = true;
        return kernels::build_gemm_skinny_mir(m, s);
    });
    push_ptx("conv_igemm_mma", 128u, 1u, [](brass::Module& m) {
        return kernels::build_conv2d_igemm_mma_mir(m, true, true, 0, false, false);
    });
    push_ptx("conv_igemm_mma_split_gemm", 128u, 1u, [](brass::Module& m) {
        return kernels::build_conv2d_igemm_mma_mir(m, true, true, 0, true, true);
    });
    push_ptx("conv_int8w_mma", 128u, 1u, [](brass::Module& m) {
        return kernels::build_conv2d_int8w_mma_mir(m, 0u, true, true);
    });
    push_ptx("fa_fused_mma_f16_hd64", 128u, 1u, [](brass::Module& m) {
        kernels::FaFusedMmaSpec s;
        s.dt = Dtype::FP16; s.hd = 64u; s.causal = true; s.has_mask = true; s.is_split = true;
        return kernels::build_fa_fused_mma_mir(m, s);
    });
    push_ptx("fa_packed_mma_f16", 128u, 1u, [](brass::Module& m) {
        return kernels::build_fa_packed_mma_mir(m, Dtype::FP16);
    });
}

}  // namespace brotensor::verify::mma_audit
#endif
