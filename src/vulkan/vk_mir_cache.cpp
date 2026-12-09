#include "vk_mir_cache.h"

#include "../jit/kernel_disk_cache.h"

#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace brotensor::detail::vulkan {

namespace {

struct MirCache {
    std::mutex mu;
    std::unordered_map<MirKey, std::unique_ptr<brass::target::SpirvKernel>, kernels::MirKeyHash> map;
};

MirCache& mir_cache() {
    static auto* c = new MirCache();
    return *c;
}

std::string mir_disk_signature(const MirKey& k, std::uint32_t block) {
    char buf[128];
    const int n = std::snprintf(
        buf, sizeof(buf), "vk_mir:%u:%u:%u:%u:%u:%u:%u:%llx:%u",
        static_cast<unsigned>(k.kind), static_cast<unsigned>(k.op),
        static_cast<unsigned>(k.dt0), static_cast<unsigned>(k.dt1),
        static_cast<unsigned>(k.dt2), static_cast<unsigned>(k.lanes),
        static_cast<unsigned>(k.flags), static_cast<unsigned long long>(k.aux),
        static_cast<unsigned>(block));
    return std::string(buf, n > 0 ? static_cast<std::size_t>(n) : 0u);
}

bool vk_mir_receipt_enabled() noexcept {
    const char* v = std::getenv("BROTENSOR_VK_MIR_RECEIPT");
    return v && std::strcmp(v, "1") == 0;
}

const brass::target::SpirvKernel* compile_mir(const MirKey& k) {
    const std::uint32_t blk = kernels::mir_block_size(k);
#if BROTENSOR_HAS_BRASS_JIT
    const std::string sig = mir_disk_signature(k, blk);
    const bool check_receipt = vk_mir_receipt_enabled();
    {
        auto cached = std::make_unique<brass::target::SpirvKernel>();
        if (jit::KernelDiskCache::instance().load_spirv_kernel(sig, *cached)) {
            bool receipt_ok = true;
            if (check_receipt) {
                std::vector<std::uint8_t> rbytes;
                brass::verify::GpuProofReceipt rec;
                brass::verify::GpuKernelContract empty_contract;
                empty_contract.local_size_x = blk;
                receipt_ok = jit::KernelDiskCache::instance().load_blob("vk_mir_receipt", sig, rbytes) &&
                             brass::verify::deserialize_gpu_proof_receipt(rbytes, rec) &&
                             brass::verify::verify_gpu_proof_receipt(rec, cached->words, empty_contract);
            }
            if (receipt_ok) {
                MirCache& cache = mir_cache();
                std::lock_guard<std::mutex> lk(cache.mu);
                auto [it, inserted] = cache.map.emplace(k, std::move(cached));
                (void)inserted;
                return it->second.get();
            }
        }
    }
#endif
    brass::Module mod("vk_mir");
    brass::Function* fn = kernels::build_mir(mod, k);
    {
        const bool cm_loop =
            (k.kind == MirKind::GemmCm || k.kind == MirKind::ConvCm ||
             k.kind == MirKind::FaCm || k.kind == MirKind::FaBwdCm);
        brass::GpuOptOptions gopt;
        gopt.opt_level = 2;
        gopt.enable_fma = true;
        gopt.enable_superopt = false;
        gopt.enable_smt_guard_elim = !(cm_loop || k.kind == MirKind::ConvDirect);
        gopt.enable_gpu_superopt = true;
        gopt.enable_small_loop_unroll = !cm_loop;
        gopt.enable_load_coalesce = !cm_loop;
        gopt.enable_proof_guided_opt = !cm_loop;
        brass::optimize_gpu_function(*fn, mod, gopt);
    }
    brass::target::SpirvOptions opts;
    opts.stage = brass::target::SpirvStage::Compute;
    opts.local_size_x = blk;
    opts.local_size_spec_constants = true;
    auto spv = std::make_unique<brass::target::SpirvKernel>(brass::target::SpirvTarget::compile(*fn, opts));
#if BROTENSOR_HAS_BRASS_JIT
    jit::KernelDiskCache::instance().store_spirv_kernel(sig, *spv);
    if (check_receipt && !spv->words.empty()) {
        brass::spirv::Module spv_mod;
        if (brass::spirv::parse_binary(spv->words, spv_mod)) {
            const auto audit = brass::verify::prove_spirv_shader_safety(spv_mod);
            if (audit.structural_ok && audit.dominance_ok && audit.shared_bounds_ok && audit.barriers_uniform) {
                brass::verify::GpuKernelContract empty_contract;
                empty_contract.local_size_x = blk;
                brass::verify::GpuMemorySafetyResult mem;
                mem.status = brass::verify::EquivStatus::ProvenEquivalent;
                mem.shared_accesses_proven = static_cast<std::uint32_t>(audit.shared_accesses.size());
                brass::verify::BarrierUniformityResult bar;
                bar.status = brass::verify::EquivStatus::ProvenEquivalent;
                bar.barriers_proven = static_cast<std::uint32_t>(audit.barriers.size());
                const auto rec = brass::verify::issue_gpu_proof_receipt(spv->words, empty_contract, mem, bar);
                const auto rbytes = brass::verify::serialize_gpu_proof_receipt(rec);
                jit::KernelDiskCache::instance().store_blob("vk_mir_receipt", sig, rbytes.data(), rbytes.size());
            }
        }
    }
#endif
    MirCache& cache = mir_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    auto [it, inserted] = cache.map.emplace(k, std::move(spv));
    (void)inserted;
    return it->second.get();
}

template <typename T>
void put_param(std::array<std::uint8_t, 128>& buf, const brass::target::SpirvKernel& sk, std::size_t idx, const T& val) {
    std::memcpy(buf.data() + sk.params[idx].offset, &val, sizeof(T));
}

bool ptr_ok(std::uint64_t p, Dtype dt, int lanes) {
    if (p == 0) return true;
    const std::uint64_t req = static_cast<std::uint64_t>(lanes) * (dt == Dtype::FP32 ? 4u : 2u);
    return (p % req) == 0u;
}

}  // namespace

MirKernel mir_kernel(DeviceCtx& d, const MirKey& key, std::uint32_t req_subgroup) {
    const brass::target::SpirvKernel* spv = nullptr;
    {
        MirCache& cache = mir_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        if (auto it = cache.map.find(key); it != cache.map.end()) spv = it->second.get();
    }
    if (!spv) spv = compile_mir(key);
    return MirKernel{spv, jit_pipeline(d, *spv, kernels::mir_block_size(key), req_subgroup)};
}

int mir_vec_lanes(Dtype dt, std::uint32_t n, std::uint64_t a0, std::uint64_t a1,
                  std::uint64_t a2, std::uint64_t a3) {
    const std::uint64_t m = a0 | a1 | a2 | a3;
    if (dt == Dtype::FP32) return (n % 4u == 0u && (m % 16u == 0u)) ? 4 : 1;
    if (n % 8u == 0u && (m % 16u == 0u)) return 8;
    if (n % 4u == 0u && (m % 8u == 0u)) return 4;
    return 1;
}

int mir_vec_lanes_mixed(Dtype dt0, Dtype dt1, std::uint32_t n, std::uint64_t a0, std::uint64_t a1) {
    if (dt0 == dt1) return mir_vec_lanes(dt0, n, a0, a1);
    const std::uint64_t m = a0 | a1;
    if (dt0 != Dtype::FP32 && dt1 != Dtype::FP32) {
        if (n % 8u == 0u && (m % 16u == 0u)) return 8;
        if (n % 4u == 0u && (m % 8u == 0u)) return 4;
        return 1;
    }
    if (n % 4u == 0u && ptr_ok(a0, dt0, 4) && ptr_ok(a1, dt1, 4)) return 4;
    return 1;
}

int mir_vec_lanes_norm(Dtype dt_x, Dtype dt_y, Dtype dt_g, std::uint32_t d,
                       std::uint64_t x, std::uint64_t y, std::uint64_t g,
                       std::uint64_t b, std::uint64_t xh, std::uint64_t s0_mask) {
    const bool any_f32 = (dt_x == Dtype::FP32) || (dt_y == Dtype::FP32) ||
                         (g != 0 && dt_g == Dtype::FP32) ||
                         (b != 0 && dt_g == Dtype::FP32) || (s0_mask != 0);
    const int candidates[2] = {any_f32 ? 4 : 8, 4};
    for (int l : candidates) {
        if (d % static_cast<std::uint32_t>(l) != 0u) continue;
        if (ptr_ok(x, dt_x, l) && ptr_ok(y, dt_y, l) && ptr_ok(g, dt_g, l) &&
            ptr_ok(b, dt_g, l) && ptr_ok(xh, dt_x, l) && ptr_ok(s0_mask, Dtype::FP32, l)) {
            return l;
        }
    }
    return 1;
}

int mir_copy2d_lanes(int elem_bytes, std::uint32_t width, std::uint32_t src_pitch,
                     std::uint32_t dst_pitch, std::uint64_t src, std::uint64_t dst) {
    const std::uint32_t u = width | src_pitch | dst_pitch;
    if (((src | dst) % 16u) != 0u) return 1;
    if (elem_bytes == 4 && (u % 4u == 0u)) return 4;
    if (elem_bytes == 2 && (u % 8u == 0u)) return 8;
    return 1;
}

void mir_dispatch_5(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                    std::uint64_t p0, std::uint64_t p1, std::uint32_t p2, float p3, float p4) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, p0);
    put_param(buf, *mk.spv, 1, p1);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(p2));
    put_param(buf, *mk.spv, 3, p3);
    put_param(buf, *mk.spv, 4, p4);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_act_bwd(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                          std::uint64_t p, std::uint64_t dy, std::uint64_t dx, std::uint32_t n, float a) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, p);
    put_param(buf, *mk.spv, 1, dy);
    put_param(buf, *mk.spv, 2, dx);
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 4, a);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_bias(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t y, std::uint64_t bias, std::uint32_t n, std::uint32_t dim, std::uint32_t l) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, y);
    put_param(buf, *mk.spv, 1, bias);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(dim));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(l));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_cast(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t src, std::uint64_t dst, std::uint32_t n) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, src);
    put_param(buf, *mk.spv, 1, dst);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(n));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_glu(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                      std::uint64_t x, std::uint64_t dy, std::uint64_t y, std::uint32_t n, std::uint32_t dim) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, dy);
    put_param(buf, *mk.spv, 2, y);
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(dim));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_rowvec(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                         std::uint64_t x, std::uint64_t v, std::uint64_t w, std::uint64_t y,
                         std::uint32_t n, std::uint32_t dim) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, v);
    put_param(buf, *mk.spv, 2, w);
    put_param(buf, *mk.spv, 3, y);
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(dim));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_reduce(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                         std::uint64_t x, std::uint64_t y, std::uint32_t m, std::uint32_t n) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(m));
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(n));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_norm(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t x, std::uint64_t y, std::uint64_t g, std::uint64_t b,
                       std::uint64_t xh, std::uint64_t s0, std::uint64_t s1,
                       std::uint32_t rows, std::uint32_t dim, float eps, float rstd) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, g);
    put_param(buf, *mk.spv, 3, b);
    put_param(buf, *mk.spv, 4, xh);
    put_param(buf, *mk.spv, 5, s0);
    put_param(buf, *mk.spv, 6, s1);
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(rows));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(dim));
    put_param(buf, *mk.spv, 9, eps);
    put_param(buf, *mk.spv, 10, rstd);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_rope(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t x, std::uint64_t y, std::uint64_t ct, std::uint64_t st,
                       std::uint64_t ch, std::uint64_t sh, std::uint64_t cw, std::uint64_t sw,
                       std::uint64_t pt, std::uint64_t ph, std::uint64_t pw,
                       std::uint32_t rows, std::uint32_t heads, std::uint32_t hd,
                       std::uint32_t dt, std::uint32_t dh, std::uint32_t dw,
                       std::int32_t offset, float ln_base) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, ct);
    put_param(buf, *mk.spv, 3, st);
    put_param(buf, *mk.spv, 4, ch);
    put_param(buf, *mk.spv, 5, sh);
    put_param(buf, *mk.spv, 6, cw);
    put_param(buf, *mk.spv, 7, sw);
    put_param(buf, *mk.spv, 8, pt);
    put_param(buf, *mk.spv, 9, ph);
    put_param(buf, *mk.spv, 10, pw);
    put_param(buf, *mk.spv, 11, static_cast<std::int32_t>(rows));
    put_param(buf, *mk.spv, 12, static_cast<std::int32_t>(heads));
    put_param(buf, *mk.spv, 13, static_cast<std::int32_t>(hd));
    put_param(buf, *mk.spv, 14, static_cast<std::int32_t>(dt));
    put_param(buf, *mk.spv, 15, static_cast<std::int32_t>(dh));
    put_param(buf, *mk.spv, 16, static_cast<std::int32_t>(dw));
    put_param(buf, *mk.spv, 17, offset);
    put_param(buf, *mk.spv, 18, ln_base);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_fill(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t dst, std::uint32_t n, std::uint32_t val) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, dst);
    put_param(buf, *mk.spv, 1, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(val));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_copy2d(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy,
                         std::uint64_t src, std::uint64_t dst,
                         std::uint32_t src_pitch, std::uint32_t dst_pitch,
                         std::uint32_t width, std::uint32_t height) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, src);
    put_param(buf, *mk.spv, 1, dst);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(src_pitch));
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(dst_pitch));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(width));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(height));
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy);
}

void mir_dispatch_transpose(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                            std::uint64_t src, std::uint64_t dst,
                            std::uint32_t batch, std::uint32_t rows, std::uint32_t cols) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, src);
    put_param(buf, *mk.spv, 1, dst);
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(batch));
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(rows));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(cols));
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy, gz);
}

void mir_dispatch_scatter(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy,
                          std::uint64_t idx, std::uint64_t keys, std::uint64_t keys_out,
                          std::uint64_t src, std::uint64_t dst,
                          std::uint32_t m, std::uint32_t r, std::uint32_t c,
                          std::uint32_t p, std::uint32_t k, std::uint32_t j) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, idx);
    put_param(buf, *mk.spv, 1, keys);
    put_param(buf, *mk.spv, 2, keys_out);
    put_param(buf, *mk.spv, 3, src);
    put_param(buf, *mk.spv, 4, dst);
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(m));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(r));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(p));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(k));
    put_param(buf, *mk.spv, 10, static_cast<std::int32_t>(j));
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy);
}

void mir_dispatch_gnorm(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy,
                        std::uint64_t x, std::uint64_t y, std::uint64_t g, std::uint64_t b,
                        std::uint64_t part, std::uint64_t rm, std::uint64_t rv,
                        std::uint32_t tile, std::uint32_t hw, std::uint32_t cpg, std::uint32_t groups,
                        std::uint32_t splits, std::uint32_t chunk, std::uint32_t total, std::uint32_t c, float eps) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, g);
    put_param(buf, *mk.spv, 3, b);
    put_param(buf, *mk.spv, 4, part);
    put_param(buf, *mk.spv, 5, rm);
    put_param(buf, *mk.spv, 6, rv);
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(tile));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(hw));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(cpg));
    put_param(buf, *mk.spv, 10, static_cast<std::int32_t>(groups));
    put_param(buf, *mk.spv, 11, static_cast<std::int32_t>(splits));
    put_param(buf, *mk.spv, 12, static_cast<std::int32_t>(chunk));
    put_param(buf, *mk.spv, 13, static_cast<std::int32_t>(total));
    put_param(buf, *mk.spv, 14, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 15, eps);
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy);
}

void mir_dispatch_bnorm(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                        std::uint64_t x, std::uint64_t y, std::uint64_t g, std::uint64_t b,
                        std::uint64_t rm, std::uint64_t rv, std::uint64_t sm, std::uint64_t sr,
                        std::uint64_t dy, std::uint64_t dg, std::uint64_t db,
                        std::uint32_t n, std::uint32_t c, std::uint32_t hw, float eps, float momentum) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, g);
    put_param(buf, *mk.spv, 3, b);
    put_param(buf, *mk.spv, 4, rm);
    put_param(buf, *mk.spv, 5, rv);
    put_param(buf, *mk.spv, 6, sm);
    put_param(buf, *mk.spv, 7, sr);
    put_param(buf, *mk.spv, 8, dy);
    put_param(buf, *mk.spv, 9, dg);
    put_param(buf, *mk.spv, 10, db);
    put_param(buf, *mk.spv, 11, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 12, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 13, static_cast<std::int32_t>(hw));
    put_param(buf, *mk.spv, 14, eps);
    put_param(buf, *mk.spv, 15, momentum);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_sampler(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                          std::uint64_t x, std::uint64_t e, std::uint64_t p, std::uint64_t y, std::uint64_t z,
                          std::uint32_t n, std::uint32_t dim, std::uint32_t half, std::uint32_t hw, std::uint32_t c,
                          float k0, float k1, float k2, float k3) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, e);
    put_param(buf, *mk.spv, 2, p);
    put_param(buf, *mk.spv, 3, y);
    put_param(buf, *mk.spv, 4, z);
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(dim));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(half));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(hw));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 10, k0);
    put_param(buf, *mk.spv, 11, k1);
    put_param(buf, *mk.spv, 12, k2);
    put_param(buf, *mk.spv, 13, k3);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_philox(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                         std::uint64_t y, std::uint64_t key, std::uint64_t counter, std::uint64_t n,
                         float p, float lo, float hi) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, y);
    put_param(buf, *mk.spv, 1, static_cast<std::int32_t>(key));
    put_param(buf, *mk.spv, 2, static_cast<std::int32_t>(key >> 32));
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(counter));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(counter >> 32));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(n >> 32));
    put_param(buf, *mk.spv, 7, p);
    put_param(buf, *mk.spv, 8, lo);
    put_param(buf, *mk.spv, 9, hi);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_remap(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                        std::uint64_t x, std::uint64_t y, std::uint64_t idx,
                        std::uint32_t c, std::uint32_t cin, std::uint32_t hi, std::uint32_t wi,
                        std::uint32_t ho, std::uint32_t wo,
                        std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
                        std::int32_t a4, std::int32_t a5, std::int32_t a6) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, idx);
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(cin));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(hi));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(wi));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(ho));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(wo));
    put_param(buf, *mk.spv, 9, a0);
    put_param(buf, *mk.spv, 10, a1);
    put_param(buf, *mk.spv, 11, a2);
    put_param(buf, *mk.spv, 12, a3);
    put_param(buf, *mk.spv, 13, a4);
    put_param(buf, *mk.spv, 14, a5);
    put_param(buf, *mk.spv, 15, a6);
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy, gz);
}

void mir_dispatch_resample(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                           std::uint64_t x, std::uint64_t y, std::uint64_t aux,
                           std::uint32_t c, std::uint32_t hi, std::uint32_t wi, std::uint32_t ho, std::uint32_t wo,
                           std::uint32_t kh, std::uint32_t kw,
                           std::int32_t sh, std::int32_t sw, std::int32_t ph, std::int32_t pw) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, y);
    put_param(buf, *mk.spv, 2, aux);
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(c));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(hi));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(wi));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(ho));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(wo));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(kh));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(kw));
    put_param(buf, *mk.spv, 10, sh);
    put_param(buf, *mk.spv, 11, sw);
    put_param(buf, *mk.spv, 12, ph);
    put_param(buf, *mk.spv, 13, pw);
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy, gz);
}

void mir_dispatch_resample_bwd(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                               std::uint64_t dy, std::uint64_t dx, std::uint64_t aux,
                               std::uint32_t planes, std::uint32_t hi, std::uint32_t wi,
                               std::uint32_t ho, std::uint32_t wo, std::int32_t pt, std::int32_t pl) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, dy);
    put_param(buf, *mk.spv, 1, dx);
    put_param(buf, *mk.spv, 2, aux);
    put_param(buf, *mk.spv, 3, static_cast<std::int32_t>(planes));
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(hi));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(wi));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(ho));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(wo));
    put_param(buf, *mk.spv, 8, pt);
    put_param(buf, *mk.spv, 9, pl);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_lstm(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t gates, std::uint64_t c, std::uint64_t y, std::uint64_t bhh,
                       std::uint64_t c0, std::uint64_t dy, std::uint64_t dz, std::uint64_t dh, std::uint64_t dc,
                       std::uint32_t b, std::uint32_t h, std::uint32_t row0) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, gates);
    put_param(buf, *mk.spv, 1, c);
    put_param(buf, *mk.spv, 2, y);
    put_param(buf, *mk.spv, 3, bhh);
    put_param(buf, *mk.spv, 4, c0);
    put_param(buf, *mk.spv, 5, dy);
    put_param(buf, *mk.spv, 6, dz);
    put_param(buf, *mk.spv, 7, dh);
    put_param(buf, *mk.spv, 8, dc);
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(b));
    put_param(buf, *mk.spv, 10, static_cast<std::int32_t>(h));
    put_param(buf, *mk.spv, 11, static_cast<std::int32_t>(row0));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_delta(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                        std::uint64_t q, std::uint64_t k, std::uint64_t v, std::uint64_t a,
                        std::uint64_t b, std::uint64_t loga, std::uint64_t s, std::uint64_t o,
                        std::uint32_t L, std::uint32_t H, std::uint32_t dk, std::uint32_t dv,
                        std::uint32_t ldq, std::uint32_t ldv) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, q);
    put_param(buf, *mk.spv, 1, k);
    put_param(buf, *mk.spv, 2, v);
    put_param(buf, *mk.spv, 3, a);
    put_param(buf, *mk.spv, 4, b);
    put_param(buf, *mk.spv, 5, loga);
    put_param(buf, *mk.spv, 6, s);
    put_param(buf, *mk.spv, 7, o);
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(L));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(H));
    put_param(buf, *mk.spv, 10, static_cast<std::int32_t>(dk));
    put_param(buf, *mk.spv, 11, static_cast<std::int32_t>(dv));
    put_param(buf, *mk.spv, 12, static_cast<std::int32_t>(ldq));
    put_param(buf, *mk.spv, 13, static_cast<std::int32_t>(ldv));
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_xent(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::uint64_t logits, std::uint64_t target, std::uint64_t mask, std::uint64_t off,
                       std::uint64_t probs, std::uint64_t dlog, std::uint64_t loss,
                       std::uint32_t rows, std::uint32_t n, std::uint32_t heads, float pos_weight) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, logits);
    put_param(buf, *mk.spv, 1, target);
    put_param(buf, *mk.spv, 2, mask);
    put_param(buf, *mk.spv, 3, off);
    put_param(buf, *mk.spv, 4, probs);
    put_param(buf, *mk.spv, 5, dlog);
    put_param(buf, *mk.spv, 6, loss);
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(rows));
    put_param(buf, *mk.spv, 8, static_cast<std::int32_t>(n));
    put_param(buf, *mk.spv, 9, static_cast<std::int32_t>(heads));
    put_param(buf, *mk.spv, 10, pos_weight);
    jit_dispatch(d, mk.pipe, buf.data(), gx);
}

void mir_dispatch_topk(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx, std::uint32_t gy,
                       std::uint64_t x, std::uint64_t vals, std::uint64_t idx, std::uint64_t off,
                       std::uint32_t rows, std::uint32_t cols, std::uint32_t k, std::uint32_t nseg) {
    std::array<std::uint8_t, 128> buf{};
    put_param(buf, *mk.spv, 0, x);
    put_param(buf, *mk.spv, 1, vals);
    put_param(buf, *mk.spv, 2, idx);
    put_param(buf, *mk.spv, 3, off);
    put_param(buf, *mk.spv, 4, static_cast<std::int32_t>(rows));
    put_param(buf, *mk.spv, 5, static_cast<std::int32_t>(cols));
    put_param(buf, *mk.spv, 6, static_cast<std::int32_t>(k));
    put_param(buf, *mk.spv, 7, static_cast<std::int32_t>(nseg));
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy);
}

void mir_dispatch_args_3d(DeviceCtx& d, const MirKernel& mk,
                          std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                          std::span<const std::uint64_t> ptrs,
                          std::span<const std::int32_t> ints,
                          std::span<const float> flts) {
    std::array<std::uint8_t, 128> buf{};
    std::size_t idx = 0;
    for (std::uint64_t p : ptrs) put_param(buf, *mk.spv, idx++, p);
    for (std::int32_t v : ints) put_param(buf, *mk.spv, idx++, v);
    for (float f : flts) put_param(buf, *mk.spv, idx++, f);
    jit_dispatch(d, mk.pipe, buf.data(), gx, gy, gz);
}

void mir_dispatch_args(DeviceCtx& d, const MirKernel& mk, std::uint32_t gx,
                       std::span<const std::uint64_t> ptrs,
                       std::span<const std::int32_t> ints,
                       std::span<const float> flts) {
    mir_dispatch_args_3d(d, mk, gx, 1u, 1u, ptrs, ints, flts);
}

void launch_mir(const gpu::Launch& l, std::span<const gpu::Arg> args) {
    DeviceCtx& d = device(l.dev.index);
    const MirKernel mk = mir_kernel(d, l.key, l.subgroup);
    if (args.size() > mk.spv->params.size()) {
        throw std::runtime_error("brotensor: vulkan launch_mir: more arguments than kernel parameters");
    }
    std::array<std::uint8_t, 128> buf{};
    for (std::size_t i = 0; i < args.size(); ++i) {
        const gpu::Arg& a = args[i];
        switch (a.kind) {
            case gpu::Arg::Kind::Ptr: put_param(buf, *mk.spv, i, gpu::addr(a.p)); break;
            case gpu::Arg::Kind::I32: put_param(buf, *mk.spv, i, a.i); break;
            case gpu::Arg::Kind::U64: put_param(buf, *mk.spv, i, a.u); break;
            case gpu::Arg::Kind::F32: put_param(buf, *mk.spv, i, a.f); break;
        }
    }
    jit_dispatch(d, mk.pipe, buf.data(), l.grid.x, l.grid.y, l.grid.z);
}

gpu::Caps mir_caps(Device dev) {
    const PhysInfo& info = device(dev.index).info();
    gpu::Caps c;
    c.subgroup = info.subgroup_size;
    c.min_subgroup = info.subgroup_size_control ? info.min_subgroup : info.subgroup_size;
    c.max_subgroup = info.subgroup_size_control ? info.max_subgroup : info.subgroup_size;
    return c;
}

}  // namespace brotensor::detail::vulkan
