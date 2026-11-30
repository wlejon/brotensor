// ─── Trace JIT compiler for Vulkan ──────────────────────────────────────────
//
// The CUDA compiler's two fusion plans (trace_plan.h), emitted as brass MIR
// (spirv_emit*.cpp), lowered by brass's SPIR-V target and dispatched on the
// device's stream through vulkan_jit.h. A trace becomes one dispatch:
//
//   1. a row-norm plan (one RMSNorm / LayerNorm plus its elementwise chain),
//   2. else an elementwise plan,
//   3. else nullptr — the caller (TraceCompiler::compile_and_cache) replays
//      the DAG op by op (trace_eager.cpp), which is the Vulkan analogue of
//      the CUDA compiler's "no fusion" throw: the CUDA caller has no eager
//      replay and takes its own eager path, Vulkan has one and uses it.
//
// Each plan compiles to a vector entry (16-byte accesses) and a scalar
// entry; bind time picks the vector one when every bound pointer is aligned
// for it, so a misaligned row view still runs. Bind also packs the push-
// constant block once, so a replay is one vkCmdBindPipeline +
// vkCmdPushConstants + vkCmdDispatch with nothing allocated.
//
// A kernel the device cannot run (a SPIR-V capability it lacks) or any other
// compile failure falls back to the eager replay too, with the reason on
// stderr once per process; BROTENSOR_JIT_STRICT=1 rethrows instead (tests).
// BROTENSOR_JIT_VULKAN=eager disables the compiler (benchmarks compare the
// two in one process; it is read on every compile, which is rare).

#include "trace_compiler.h"
#include "trace_contract.h"
#include "trace_dag.h"
#include "trace_cache.h"
#include "trace_plan.h"
#include "spirv_emit.h"
#include "kernel_disk_cache.h"

#include "../vulkan/vulkan_jit.h"

#include <brass/verify/gpu_proof_receipt.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace brotensor::jit::vulkan_trace {

namespace dv = ::brotensor::detail::vulkan;

namespace {

// Push block for one bound launch; the layout comes from the kernel's
// SpirvKernel::params (outputs, inputs, then the slot count for elementwise).
struct Push {
    std::array<std::uint8_t, 256> bytes{};
};

bool aligned(void* p, int bytes) {
    return (reinterpret_cast<std::uintptr_t>(p) % static_cast<std::uintptr_t>(bytes)) == 0;
}

void put(Push& pb, const brass::target::SpirvParam& prm, std::uint64_t v) {
    std::memcpy(pb.bytes.data() + prm.offset, &v, prm.size);   // little-endian
}

std::shared_ptr<Push> pack(const brass::target::SpirvKernel& k, const std::vector<void*>& outs,
                           const std::vector<void*>& ins, const std::uint32_t* count) {
    auto pb = std::make_shared<Push>();
    std::size_t i = 0;
    for (void* p : outs) put(*pb, k.params.at(i++), dv::addr(p));
    for (void* p : ins) put(*pb, k.params.at(i++), dv::addr(p));
    if (count) put(*pb, k.params.at(i++), *count);
    if (i != k.params.size()) throw std::logic_error("brotensor::jit: vulkan push block does not match the kernel");
    return pb;
}

// Per-buffer access width of the vector entry, for the alignment test.
void access_widths(const plan::ElementwisePlan& ew, int lanes, std::vector<int>& in_w,
                   std::vector<int>& out_w) {
    in_w.resize(ew.inputs.size());
    out_w.resize(ew.outputs.size());
    for (std::size_t i = 0; i < ew.inputs.size(); ++i) {
        in_w[i] = plan::elem_bytes(ew.inputs[i].dtype) *
                  (ew.inputs[i].bcast == BroadcastKind::Scalar ? 1 : lanes);
    }
    for (std::size_t i = 0; i < ew.outputs.size(); ++i) {
        out_w[i] = plan::elem_bytes(ew.outputs[i].dtype) * lanes;
    }
}

bool all_aligned(const std::vector<void*>& ins, const std::vector<void*>& outs,
                 const std::vector<int>& in_w, const std::vector<int>& out_w) {
    for (std::size_t i = 0; i < ins.size(); ++i) {
        if (!aligned(ins[i], in_w[i])) return false;
    }
    for (std::size_t i = 0; i < outs.size(); ++i) {
        if (!aligned(outs[i], out_w[i])) return false;
    }
    return true;
}

// The compiled pair for one plan, shared by every rebound handle.
struct Compiled {
    dv::DeviceCtx* ctx = nullptr;
    std::optional<brass::target::SpirvKernel> vec;
    brass::target::SpirvKernel scalar;
    std::optional<brass::verify::GpuKernelContract> vec_contract;
    brass::verify::GpuKernelContract scalar_contract;
    dv::JitPipeline vec_pipe, scalar_pipe;
};

std::uint64_t plan_buffer_bytes(const plan::ElementwisePlan& ew, const plan::BufferSpec& s) {
    const std::uint64_t eb = static_cast<std::uint64_t>(std::max(1, plan::elem_bytes(s.dtype)));
    switch (s.bcast) {
        case BroadcastKind::Scalar: return eb;
        case BroadcastKind::Row: return static_cast<std::uint64_t>(std::max(1, ew.cols)) * eb;
        case BroadcastKind::Col: return static_cast<std::uint64_t>(std::max(1, ew.rows)) * eb;
        case BroadcastKind::Full:
        default: return static_cast<std::uint64_t>(std::max<std::int64_t>(1, ew.numel)) * eb;
    }
}

void plan_expected_bytes(const plan::ElementwisePlan& ew,
                         std::vector<std::uint64_t>& out_bytes,
                         std::vector<std::uint64_t>& in_bytes) {
    out_bytes.clear();
    in_bytes.clear();
    out_bytes.reserve(ew.outputs.size());
    in_bytes.reserve(ew.inputs.size());
    for (const auto& s : ew.outputs) out_bytes.push_back(plan_buffer_bytes(ew, s));
    for (const auto& s : ew.inputs) in_bytes.push_back(plan_buffer_bytes(ew, s));
}

bool load_verified_spirv_entry(KernelDiskCache& cache,
                               const std::string& sig,
                               const brass::verify::GpuKernelContract& contract,
                               brass::target::SpirvKernel& out_kernel) {
    if (!cache.load_spirv_kernel(sig, out_kernel)) return false;
    std::vector<std::uint8_t> rbytes;
    if (!cache.load_blob("vk_trace_receipt", sig, rbytes)) return false;
    brass::verify::GpuProofReceipt receipt;
    if (!brass::verify::deserialize_gpu_proof_receipt(rbytes, receipt)) return false;
    return brass::verify::verify_gpu_proof_receipt(
        receipt, out_kernel.words, contract, nullptr, /*require_pure_smt=*/true);
}

std::vector<std::uint8_t> verify_trace_kernel_or_throw(
    const brass::target::SpirvKernel& kernel,
    const brass::verify::GpuKernelContract& contract,
    const char* label) {
    const spirv::TraceProofResult res = spirv::verify_and_issue_trace_receipt(kernel, contract);
    if (!res.proven) {
        throw std::runtime_error(
            std::string("brotensor::jit: SPIR-V safety verification failed (") + label + "): " +
            res.diagnostic);
    }
    return brass::verify::serialize_gpu_proof_receipt(res.receipt);
}

std::shared_ptr<TraceHandleImpl> make_handle(std::shared_ptr<const Compiled> cc, bool use_vec,
                                             std::shared_ptr<Push> push, std::uint32_t gx,
                                             std::uint32_t gy, const char* name) {
    auto h = std::make_shared<TraceHandleImpl>();
    h->launch_count = 1;
    h->fusion_name = name;
    const dv::JitPipeline pipe = use_vec ? cc->vec_pipe : cc->scalar_pipe;
    dv::DeviceCtx* ctx = cc->ctx;
    h->execute_fn = [cc, ctx, pipe, push, gx, gy]() {
        dv::jit_dispatch(*ctx, pipe, push->bytes.data(), gx, gy);
    };
    return h;
}

std::vector<void*> buffers(const TraceDAG& dag, const std::vector<plan::BufferSpec>& specs) {
    std::vector<void*> out;
    for (const auto& s : specs) out.push_back(dag.node(s.node_id).buffer);
    return out;
}

template <typename EmitFn>
spirv::Kernels emit_or_load_spirv(const char* tag,
                                   const TraceDAG& dag,
                                   int lanes,
                                   const brass::verify::GpuKernelContract& scalar_contract,
                                   const brass::verify::GpuKernelContract* vec_contract,
                                   EmitFn&& emit_fn) {
    auto& cache = KernelDiskCache::instance();
    // Everything the emitters read: the plan kind, its vector width and the
    // whole DAG (not its 64-bit digest, whose collision would be a wrong hit).
    const std::string base = std::string(tag) + "/v" + std::to_string(lanes) + "/" + dag.key_material();
    spirv::Kernels k;
    if (lanes > 1 && vec_contract) {
        brass::target::SpirvKernel vk;
        if (load_verified_spirv_entry(cache, base + "/s", scalar_contract, k.scalar) &&
            load_verified_spirv_entry(cache, base + "/v", *vec_contract, vk)) {
            k.vec = std::move(vk);
            return k;
        }
    } else if (load_verified_spirv_entry(cache, base + "/s", scalar_contract, k.scalar)) {
        return k;
    }

    k = emit_fn();
    const std::vector<std::uint8_t> s_receipt =
        verify_trace_kernel_or_throw(k.scalar, scalar_contract, "scalar");
    std::vector<std::uint8_t> v_receipt;
    if (k.vec) {
        if (!vec_contract) {
            throw std::logic_error("brotensor::jit: missing vector GpuKernelContract for trace kernel");
        }
        v_receipt = verify_trace_kernel_or_throw(*k.vec, *vec_contract, "vec");
    }

    cache.store_spirv_kernel(base + "/s", k.scalar);
    cache.store_blob("vk_trace_receipt", base + "/s", s_receipt.data(), s_receipt.size());
    if (k.vec) {
        cache.store_spirv_kernel(base + "/v", *k.vec);
        cache.store_blob("vk_trace_receipt", base + "/v", v_receipt.data(), v_receipt.size());
    }
    return k;
}

// ── elementwise ─────────────────────────────────────────────────────────────

std::shared_ptr<TraceHandleImpl> compile_elementwise(const TraceDAG& dag, const plan::ElementwisePlan& ew,
                                                     std::shared_ptr<Compiled> cc) {
    cc->scalar_contract = spirv::build_elementwise_contract(ew, 1);
    if (ew.vec > 1) cc->vec_contract = spirv::build_elementwise_contract(ew, ew.vec);

    spirv::Kernels k = emit_or_load_spirv(
        "vk_trace_ew", dag, ew.vec, cc->scalar_contract,
        cc->vec_contract ? &*cc->vec_contract : nullptr,
        [&] { return spirv::emit_elementwise(dag, ew); });
    cc->vec = std::move(k.vec);
    cc->scalar = std::move(k.scalar);
    if (cc->vec) cc->vec_pipe = dv::jit_pipeline(*cc->ctx, *cc->vec, spirv::kEwBlock);
    cc->scalar_pipe = dv::jit_pipeline(*cc->ctx, cc->scalar, spirv::kEwBlock);

    const int lanes = ew.vec;
    const std::int64_t numel = ew.numel;
    std::vector<int> in_w, out_w;
    access_widths(ew, lanes, in_w, out_w);
    std::vector<std::uint64_t> out_bytes, in_bytes;
    plan_expected_bytes(ew, out_bytes, in_bytes);
    std::shared_ptr<const Compiled> ccc = cc;

    auto bind = [ccc, lanes, numel, in_w, out_w, out_bytes, in_bytes](
                    const std::vector<void*>& ins,
                    const std::vector<void*>& outs) {
        const bool use_vec = ccc->vec.has_value() && all_aligned(ins, outs, in_w, out_w);
        const std::uint32_t slots = static_cast<std::uint32_t>(use_vec ? numel / lanes : numel);

        std::vector<std::uint64_t> out_addrs, in_addrs;
        out_addrs.reserve(outs.size());
        in_addrs.reserve(ins.size());
        for (void* p : outs) out_addrs.push_back(dv::addr(p));
        for (void* p : ins) in_addrs.push_back(dv::addr(p));
        const brass::verify::GpuKernelContract& active_contract =
            use_vec ? *ccc->vec_contract : ccc->scalar_contract;
        std::string verr;
        if (!spirv::validate_trace_bind_args(
                active_contract, out_addrs, in_addrs, out_bytes, in_bytes, &slots, &verr)) {
            throw std::runtime_error("brotensor::jit: elementwise contract validation failed: " + verr);
        }

        std::uint64_t grid = (slots + spirv::kEwBlock - 1) / spirv::kEwBlock;
        if (grid == 0) grid = 1;
        if (grid > 65535) grid = 65535;   // grid-stride loop covers the rest
        auto push = pack(use_vec ? *ccc->vec : ccc->scalar, outs, ins, &slots);
        return make_handle(ccc, use_vec, push, static_cast<std::uint32_t>(grid), 1,
                           use_vec ? "elementwise-vec" : "elementwise-scalar");
    };

    auto h = bind(buffers(dag, ew.inputs), buffers(dag, ew.outputs));
    h->rebind_fn = [bind](const std::vector<void*>& in_b, const std::vector<void*>& out_b) {
        return bind(in_b, out_b);
    };
    return h;
}

// ── row-norm ────────────────────────────────────────────────────────────────

std::shared_ptr<TraceHandleImpl> compile_row_norm(const TraceDAG& dag, const plan::RowNormPlan& rn,
                                                  std::shared_ptr<Compiled> cc) {
    const plan::ElementwisePlan& ew = rn.ew;
    cc->scalar_contract = spirv::build_row_norm_contract(rn, 1);
    if (ew.vec > 1) cc->vec_contract = spirv::build_row_norm_contract(rn, ew.vec);

    spirv::Kernels k = emit_or_load_spirv(
        "vk_trace_rn", dag, ew.vec, cc->scalar_contract,
        cc->vec_contract ? &*cc->vec_contract : nullptr,
        [&] { return spirv::emit_row_norm(dag, rn); });
    cc->vec = std::move(k.vec);
    cc->scalar = std::move(k.scalar);

    const int rows = ew.rows, cols = ew.cols, lanes = ew.vec;
    int tpr = 0, rpb = 0;
    if (cc->vec) {
        plan::row_norm_geometry(cols, rows, lanes, tpr, rpb);
        cc->vec_pipe = dv::jit_pipeline(*cc->ctx, *cc->vec, static_cast<std::uint32_t>(tpr * rpb));
    }
    plan::row_norm_geometry(cols, rows, 1, tpr, rpb);
    cc->scalar_pipe = dv::jit_pipeline(*cc->ctx, cc->scalar, static_cast<std::uint32_t>(tpr * rpb));

    const bool is_ln = (rn.reduce == plan::RowReduce::Mean);
    std::vector<int> in_w, out_w;
    access_widths(ew, lanes, in_w, out_w);
    std::vector<std::uint64_t> out_bytes, in_bytes;
    plan_expected_bytes(ew, out_bytes, in_bytes);
    std::shared_ptr<const Compiled> ccc = cc;

    auto bind = [ccc, rows, cols, lanes, is_ln, in_w, out_w, out_bytes, in_bytes](
                    const std::vector<void*>& ins,
                    const std::vector<void*>& outs) {
        const bool use_vec = ccc->vec.has_value() && all_aligned(ins, outs, in_w, out_w);
        std::vector<std::uint64_t> out_addrs, in_addrs;
        out_addrs.reserve(outs.size());
        in_addrs.reserve(ins.size());
        for (void* p : outs) out_addrs.push_back(dv::addr(p));
        for (void* p : ins) in_addrs.push_back(dv::addr(p));
        const brass::verify::GpuKernelContract& active_contract =
            use_vec ? *ccc->vec_contract : ccc->scalar_contract;
        std::string verr;
        if (!spirv::validate_trace_bind_args(
                active_contract, out_addrs, in_addrs, out_bytes, in_bytes, nullptr, &verr)) {
            throw std::runtime_error("brotensor::jit: row-norm contract validation failed: " + verr);
        }

        // The entry decides the tiling: the scalar entry covers a row with
        // more threads, so its geometry is its own.
        int t = 0, r = 0;
        plan::row_norm_geometry(cols, rows, use_vec ? lanes : 1, t, r);
        const std::uint32_t groups = static_cast<std::uint32_t>((rows + r - 1) / r);
        const std::uint32_t gx = groups < 65535u ? groups : 65535u;
        const std::uint32_t gy = (groups + gx - 1) / gx;
        auto push = pack(use_vec ? *ccc->vec : ccc->scalar, outs, ins, nullptr);
        const char* name = is_ln ? (use_vec ? "row-layernorm-chain" : "row-layernorm-chain-scalar")
                                 : (use_vec ? "row-rmsnorm-chain" : "row-rmsnorm-chain-scalar");
        return make_handle(ccc, use_vec, push, gx, gy, name);
    };

    auto h = bind(buffers(dag, ew.inputs), buffers(dag, ew.outputs));
    h->rebind_fn = [bind](const std::vector<void*>& in_b, const std::vector<void*>& out_b) {
        return bind(in_b, out_b);
    };
    return h;
}

// What the kernels can address: one Vulkan device, 32-bit element indices,
// and a push block within the pipeline layout.
dv::DeviceCtx* device_for(const TraceDAG& dag) {
    if (dag.nodes().empty()) return nullptr;
    const Device d = dag.nodes().front().device;
    if (!d.is_vulkan()) return nullptr;
    for (const auto& n : dag.nodes()) {
        if (n.device != d) return nullptr;
    }
    return &dv::device(d.index);
}

bool addressable(const plan::ElementwisePlan& ew, dv::DeviceCtx& ctx) {
    if (ew.numel <= 0 || ew.numel >= (std::int64_t(1) << 31)) return false;
    const std::size_t push = 8 * (ew.inputs.size() + ew.outputs.size()) + 4;
    return push <= ctx.pipelines().push_bytes();
}

std::shared_ptr<TraceHandleImpl> compile_plans(const TraceDAG& dag, dv::DeviceCtx& ctx) {
    if (!spirv::ops_supported(dag)) return nullptr;
    auto cc = std::make_shared<Compiled>();
    cc->ctx = &ctx;
    plan::RowNormPlan rn;
    if (plan::build_row_norm_plan(dag, rn)) {
        return addressable(rn.ew, ctx) ? compile_row_norm(dag, rn, cc) : nullptr;
    }
    for (const auto& n : dag.nodes()) {
        if (n.op == TraceOpKind::RMSNorm || n.op == TraceOpKind::LayerNorm) return nullptr;
    }
    plan::ElementwisePlan ew;
    if (!plan::build_plan(dag, ew) || !addressable(ew, ctx)) return nullptr;
    return compile_elementwise(dag, ew, cc);
}

bool env_is(const char* name, const char* value) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, value) == 0;
}

}  // namespace

std::shared_ptr<TraceHandleImpl> compile_vulkan(const TraceDAG& dag, FusionPattern /*pattern*/) {
    if (env_is("BROTENSOR_JIT_VULKAN", "eager")) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<TraceHandleImpl> h;
    try {
        dv::DeviceCtx* ctx = device_for(dag);
        if (!ctx) return nullptr;
        h = compile_plans(dag, *ctx);
    } catch (const std::exception& e) {
        if (env_is("BROTENSOR_JIT_STRICT", "1")) throw;
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                         "brotensor: the Vulkan trace compiler failed (%s); replaying traces op by op\n",
                         e.what());
        }
        return nullptr;
    }
    if (h) {
        h->compile_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count();
    }
    return h;
}

namespace {
struct VulkanTraceRegistrar {
    VulkanTraceRegistrar() { register_vulkan_trace_compiler(&compile_vulkan); }
};
VulkanTraceRegistrar s_vulkan_trace_registrar;
}  // namespace

}  // namespace brotensor::jit::vulkan_trace
