#include "ops_gemm_mir.h"

#include "cu_mir_cache.h"
#include "cuda_driver.h"
#include "cuda_profile.h"
#include "detail/cuda_check.h"
#include "../vulkan/shaders/op_codes.h"

#include <brotensor/ops/activation.h>
#include <brotensor/ops/elementwise.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace brotensor {
void* cuda_current_stream();
}

namespace brotensor::detail::cuda {

bool gemm_f32_nt_mma(const float* A, const float* W, const float* bias, float* C, int m, int n, int k);

namespace {

std::uintptr_t addr(const void* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

std::size_t elem_sz(Dtype dt) {
    switch (dt) {
        case Dtype::FP32: return 4u;
        case Dtype::FP16:
        case Dtype::BF16: return 2u;
        default:
            throw std::runtime_error("ops_gemm_mir: unsupported floating dtype");
    }
}

std::uint64_t cdiv64(std::uint64_t a, std::uint64_t b) {
    return (a + b - 1u) / b;
}

const std::uint8_t* ptr_add_elems(const void* p, std::int64_t elems, Dtype dt) {
    return static_cast<const std::uint8_t*>(p) + static_cast<std::size_t>(elems) * elem_sz(dt);
}

std::uint8_t* ptr_add_elems_mut(void* p, std::int64_t elems, Dtype dt) {
    return static_cast<std::uint8_t*>(p) + static_cast<std::size_t>(elems) * elem_sz(dt);
}

// The profiler's work for `batch` products on the FP32 pipes.
void note_gemm_work(int batch, int m, int n, int k, Dtype dt_a, Dtype dt_b, Dtype dt_c) {
    if (!prof::active()) return;
    prof::gemm_work(batch, m, n, k, static_cast<double>(elem_sz(dt_a)), static_cast<double>(elem_sz(dt_b)),
                    static_cast<double>(elem_sz(dt_c)), false);
}

}  // namespace

void dispatch_mir_gemm_simt(const void* a, Dtype dt_a,
                            const void* b, Dtype dt_b,
                            void* c, Dtype dt_c,
                            const void* bias, Dtype dt_bias,
                            int batch, int m, int n, int k,
                            int lda, int ldb, int ldc,
                            std::int64_t sa, std::int64_t sb, std::int64_t sc,
                            bool ta, bool nb,
                            int epi, int act,
                            const Device& dev) {
    if (batch <= 0 || m <= 0 || n <= 0) return;
    // A large FP32 X W^T goes to the tensor cores, operands split into BF16
    // hi + lo (FP32's range, ~17 bits), sums in FP32. The epilogue's
    // activation and accumulate (bias, then act, then += C) run as one pass
    // after it: the kernel splits K, so its own epilogue sees partial sums.
    if (batch == 1 && !ta && !nb && dt_a == Dtype::FP32 && dt_b == Dtype::FP32 && dt_c == Dtype::FP32 &&
        (bias == nullptr || dt_bias == Dtype::FP32) && (epi == EPI_STORE || epi == EPI_ACCUM) &&
        act >= LACT_NONE && act <= LACT_QUICK_GELU && lda == k && ldb == k && ldc == n) {
        Tensor tmp;
        float* y = static_cast<float*>(c);
        if (epi == EPI_ACCUM) {
            tmp = Tensor::empty_on(dev, m, n, Dtype::FP32);
            y = static_cast<float*>(tmp.data);
        }
        if (gemm_f32_nt_mma(static_cast<const float*>(a), static_cast<const float*>(b),
                            static_cast<const float*>(bias), y, m, n, k)) {
            Tensor yv = Tensor::view(dev, y, m, n, Dtype::FP32);
            switch (act) {
                case LACT_RELU:       ::brotensor::relu_forward(yv, yv); break;
                case LACT_GELU_TANH:  ::brotensor::gelu_forward(yv, yv); break;
                case LACT_GELU_EXACT: ::brotensor::gelu_exact_forward(yv, yv); break;
                case LACT_SILU:       ::brotensor::silu_forward(yv, yv); break;
                case LACT_QUICK_GELU: ::brotensor::quick_gelu_forward(yv, yv); break;
                default: break;
            }
            if (epi == EPI_ACCUM) {
                Tensor cv = Tensor::view(dev, c, m, n, Dtype::FP32);
                ::brotensor::add_inplace(cv, yv);
            }
            return;
        }
    }
    // A few rows against a wide (k, n) B: a 64/128-row tile would be mostly
    // padding, so each thread streams 4 columns of B instead (Gemv NN).
    if (nb && !ta && m <= 8 && n >= 4096 && k > 0 && (epi == EPI_STORE) &&
        (bias == nullptr || dt_bias == dt_c)) {
        for (int z = 0; z < batch; ++z) {
            const void* az = ptr_add_elems(a, static_cast<std::int64_t>(z) * sa, dt_a);
            const void* bz = ptr_add_elems(b, static_cast<std::int64_t>(z) * sb, dt_b);
            void* cz = ptr_add_elems_mut(c, static_cast<std::int64_t>(z) * sc, dt_c);
            const bool vec = (n % 4 == 0) && (ldb % 4 == 0) &&
                             (addr(bz) % static_cast<std::uintptr_t>(4 * elem_sz(dt_b)) == 0u);
            const std::uint32_t op = static_cast<std::uint32_t>(m) | (static_cast<std::uint32_t>(act) << 8);
            const std::uint8_t flags = static_cast<std::uint8_t>((vec ? 1u : 0u) | (bias ? 2u : 0u) | 4u);
            CUfunction fn = mir_function({MirKind::Gemv, op, dt_a, dt_b, 1u, dt_c, flags});
            constexpr std::uint32_t kThreads = 64;
            const std::uint64_t blocks = cdiv64(cdiv64(static_cast<std::uint64_t>(n), 4u), kThreads);
            const std::uint32_t gx = static_cast<std::uint32_t>(std::min<std::uint64_t>(blocks, 65535u));
            const std::uint32_t gy = static_cast<std::uint32_t>(cdiv64(blocks, gx));
            const std::uintptr_t ptrs[] = {addr(az), addr(bz), addr(cz), bias ? addr(bias) : 0u};
            const std::int32_t ints[] = {m, n, k, lda, ldb, ldc, 0};
            note_gemm_work(1, m, n, k, dt_a, dt_b, dt_c);
            mir_dispatch_args_3d(fn, gx, gy, 1u, kThreads, ptrs, ints, {});
        }
        return;
    }
    // A small output over a long K (DC-AE's linear attention, (33, N) @ (N, 32)):
    // the tile grid is a CTA or two that walk all of K. Split K instead: chunk 0
    // (with the remainder) writes C, chunks 1..S-1 run as one batched launch
    // into FP32 partials, and a fold adds them into C.
    thread_local bool in_split = false;
    if (!in_split && batch == 1 && epi == EPI_STORE && act == 0 && bias == nullptr && ldc == n &&
        k >= 1024) {
        const std::uint64_t tiles = cdiv64(m, 64u) * cdiv64(n, 64u);
        const int sms = sm_count();
        const std::uint64_t splits = std::min<std::uint64_t>(
            {static_cast<std::uint64_t>(sms) / tiles, static_cast<std::uint64_t>(k) / 128u, 64u});
        if (splits >= 2) {
            const int S = static_cast<int>(splits);
            const int kc = k / S;
            const int k0 = k - (S - 1) * kc;
            // Elements to step one k: along A's row (or down its column when
            // A is stored (k, m)); down B's column (or along its row when B is (n, k)).
            const std::int64_t a_k = ta ? lda : 1;
            const std::int64_t b_k = nb ? ldb : 1;
            // A 16-bit C takes chunk 0 as an FP32 partial too (C zeroed, every
            // chunk folded), so the sum is rounded to C's dtype once.
            const bool c32 = (dt_c == Dtype::FP32);
            const int np = c32 ? S - 1 : S;
            const std::int64_t mn = static_cast<std::int64_t>(m) * n;
            Tensor part = Tensor::empty_on(dev, np * m, n, Dtype::FP32);
            in_split = true;
            if (c32) {
                dispatch_mir_gemm_simt(a, dt_a, b, dt_b, c, dt_c, nullptr, dt_bias, 1, m, n, k0,
                                       lda, ldb, ldc, 0, 0, 0, ta, nb, EPI_STORE, 0, dev);
            } else {
                BROTENSOR_CUDA_CHECK(memset_zero_async(
                    c, static_cast<std::size_t>(mn) * elem_sz(dt_c),
                    reinterpret_cast<CUstream>(::brotensor::cuda_current_stream())));
                dispatch_mir_gemm_simt(a, dt_a, b, dt_b, part.data, Dtype::FP32, nullptr, dt_bias, 1,
                                       m, n, k0, lda, ldb, n, 0, 0, 0, ta, nb, EPI_STORE, 0, dev);
            }
            in_split = false;
            void* rest = c32 ? part.data : ptr_add_elems_mut(part.data, mn, Dtype::FP32);
            dispatch_mir_gemm_simt(ptr_add_elems(a, k0 * a_k, dt_a), dt_a,
                                   ptr_add_elems(b, k0 * b_k, dt_b), dt_b,
                                   rest, Dtype::FP32, nullptr, dt_bias, S - 1, m, n, kc,
                                   lda, ldb, n, kc * a_k, kc * b_k, mn, ta, nb, EPI_STORE, 0, dev);
            CUfunction ffn = mir_function({MirKind::ConvAux, 7u, dt_c});
            const std::uintptr_t fptrs[] = {addr(part.data), addr(c)};
            const std::int32_t fints[] = {static_cast<std::int32_t>(mn), np};
            mir_dispatch_args_3d(ffn, static_cast<std::uint32_t>(cdiv64(mn, 256u)), 1u, 1u, 256u,
                                 fptrs, fints, {});
            return;
        }
    }
    const bool geglu = (epi == EPI_GEGLU);
    const bool swiglu = (epi == EPI_SWIGLU);
    if ((geglu || swiglu) && batch != 1) {
        throw std::runtime_error("dispatch_mir_gemm_simt: batched GLU epilogue is unsupported");
    }

    Dtype dc = dt_c;
    void* c_out = c;
    int ldc_run = ldc;
    Tensor scratch;
    if (geglu) {
        scratch = Tensor::empty_on(dev, m, n, Dtype::FP32);
        dc = Dtype::FP32;
        c_out = scratch.data;
        ldc_run = n;
    }

    const std::uint64_t tiles_big = cdiv64(m, 128u) * cdiv64(n, 128u) * static_cast<std::uint64_t>(batch);
    const bool big128 = (!swiglu && tiles_big >= 160u);
    const std::uint64_t tile = big128 ? 128u : 64u;
    const std::uint32_t epi_run = static_cast<std::uint32_t>(geglu ? EPI_STORE : epi);
    const std::uint32_t op = epi_run | (static_cast<std::uint32_t>(act) << 4) |
                             (static_cast<std::uint32_t>(dt_bias) << 8);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (big128 ? 1u : 0u) | (ta ? 2u : 0u) | (nb ? 4u : 0u) | (bias ? 8u : 0u));

    CUfunction fn = mir_function({MirKind::GemmSimt, op, dt_a, dt_b, 1u, dc, flags});
    const std::uint64_t n_grid = swiglu ? static_cast<std::uint64_t>(n / 2) : static_cast<std::uint64_t>(n);
    const std::uint32_t gx = static_cast<std::uint32_t>(cdiv64(n_grid, tile));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv64(m, tile));
    if (gy > 65535u) {
        throw std::runtime_error("dispatch_mir_gemm_simt: matrix M exceeds CUDA grid.y limit");
    }

    const std::int64_t i32_max = std::numeric_limits<std::int32_t>::max();
    const bool large_stride = (batch > 1) && (sa > i32_max || sb > i32_max || sc > i32_max);
    const int step_z = large_stride ? 1 : 65535;
    for (int z0 = 0; z0 < batch; z0 += step_z) {
        const int nz = std::min(step_z, batch - z0);
        const std::uintptr_t ptrs[] = {
            addr(ptr_add_elems(a, static_cast<std::int64_t>(z0) * sa, dt_a)),
            addr(ptr_add_elems(b, static_cast<std::int64_t>(z0) * sb, dt_b)),
            addr(ptr_add_elems_mut(c_out, static_cast<std::int64_t>(z0) * sc, dc)),
            bias ? addr(bias) : 0u,
        };
        const std::int32_t ints[] = {
            m, n, k, lda, ldb, ldc_run,
            large_stride ? 0 : static_cast<std::int32_t>(sa),
            large_stride ? 0 : static_cast<std::int32_t>(sb),
            large_stride ? 0 : static_cast<std::int32_t>(sc),
        };
        note_gemm_work(nz, m, n, k, dt_a, dt_b, dc);
        mir_dispatch_args_3d(fn, gx, gy, static_cast<std::uint32_t>(nz), 256u, ptrs, ints, {});
    }

    if (geglu) {
        const std::uint32_t half = static_cast<std::uint32_t>(n / 2);
        if (static_cast<std::uint32_t>(ldc) != half) {
            throw std::runtime_error("dispatch_mir_gemm_simt: GLU output must be contiguous");
        }
        const std::uint32_t count = static_cast<std::uint32_t>(m) * half;
        CUfunction glu_fn = mir_function({MirKind::Glu, GLU_GEGLU_PAIRS, Dtype::FP32, dt_c, 1u});
        mir_dispatch_glu(glu_fn, mir_groups_1d(count, 1), scratch.data, nullptr, c, count, half);
    }
}

void dispatch_mir_gemv(const void* a, Dtype dt_a,
                       const void* b, Dtype dt_b,
                       void* c, Dtype dt_c,
                       const void* bias,
                       int m, int n, int k,
                       int lda, int ldb, int ldc,
                       int epi, int act) {
    if (m <= 0 || n <= 0) return;
    const bool glu = (epi == EPI_GEGLU || epi == EPI_SWIGLU);
    const int half_n = n / 2;
    const int nout = glu ? half_n : n;
    const std::uint64_t groups = cdiv64(static_cast<std::uint64_t>(nout), 4u);
    const std::uint32_t gx = static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, 65535u));
    const std::uint32_t gy = static_cast<std::uint32_t>(cdiv64(groups, gx));
    const int max_mb = 8;

    for (int r0 = 0; r0 < m; r0 += max_mb) {
        const int mb = std::min(max_mb, m - r0);
        const void* a_sub = ptr_add_elems(a, static_cast<std::int64_t>(r0) * lda, dt_a);
        void* c_sub = ptr_add_elems_mut(c, static_cast<std::int64_t>(r0) * ldc, dt_c);
        const bool vec = k > 0 && (k % 8 == 0) && (lda % 8 == 0) && (ldb % 8 == 0) &&
                         (addr(a_sub) % 16u == 0u) && (addr(b) % 16u == 0u);
        const std::uint32_t op = static_cast<std::uint32_t>(mb) |
                                 (static_cast<std::uint32_t>(epi) << 4) |
                                 (static_cast<std::uint32_t>(act) << 8);
        const std::uint8_t flags = static_cast<std::uint8_t>((vec ? 1u : 0u) | (bias ? 2u : 0u));
        CUfunction fn = mir_function({MirKind::Gemv, op, dt_a, dt_b, 1u, dt_c, flags});
        const std::uintptr_t ptrs[] = {addr(a_sub), addr(b), addr(c_sub), bias ? addr(bias) : 0u};
        const std::int32_t ints[] = {mb, n, k, lda, ldb, ldc, half_n};
        note_gemm_work(1, mb, n, k, dt_a, dt_b, dt_c);
        mir_dispatch_args_3d(fn, gx, gy, 1u, 256u, ptrs, ints, {});
    }
}

void dispatch_mir_swiglu(const Tensor& r, Tensor& y, int m, int n) {
    const std::uint32_t half = static_cast<std::uint32_t>(n / 2);
    const std::uint32_t count = static_cast<std::uint32_t>(m) * half;
    if (count == 0u) return;
    int lanes = 1;
    if ((half % 4u) == 0u) {
        const int ml = mir_vec_lanes(r.dtype, half, addr(r.data), addr(y.data));
        if ((half % static_cast<std::uint32_t>(ml)) == 0u) lanes = ml;
    }
    CUfunction fn = mir_function(
        {MirKind::Glu, GLU_SWIGLU, r.dtype, r.dtype, static_cast<std::uint8_t>(lanes)});
    mir_dispatch_glu(fn, mir_groups_1d(count, lanes), r.data, nullptr, y.data, count, half);
}

}  // namespace brotensor::detail::cuda
