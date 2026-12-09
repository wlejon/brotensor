// Spectral ops on every GPU backend (brosoundml): the complex elementwise
// ops, fft / ifft / rfft / irfft and their adjoints, and stft / istft with
// theirs. Contracts follow the CPU backend (src/cpu/fft.cpp, stft.cpp): FP32,
// complex data interleaved [re, im] along the columns, "backward"
// normalisation, every length allowed (no power-of-two requirement).
//
// A power-of-two STFT frame is one workgroup's in-shared-memory FFT
// (SP_STFT_FFT / SP_ISTFT_FFT). Every other transform is a matrix product
// against a DFT basis (SP_BASIS, built on the device per call in row chunks of
// at most 16 Mi elements) through gpu::gemm: O(L^2) a row at GEMM speed, the
// right trade for the frame sizes these models use. The STFT reads its frames
// in place (the padded signal with a row pitch of hop_length) and folds the
// window and the normalisation into the basis; the inverse's overlap-add and
// COLA division are one gather (SP_OLA).
// Kernels: src/kernels/mir_spectral.cpp.

#include "common.h"
#include "ops.h"
#include "../kernels/mir_spectral.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace brotensor::gpu {

using kernels::MirKey;
using kernels::MirKind;

namespace {

void need(const char* op, bool ok, const char* what) {
    if (!ok) fail(op, what);
}

void need32(const char* op, const Tensor& t, const char* name) {
    if (t.dtype != Dtype::FP32) fail(op, std::string(name) + " must be FP32 (audio ops are FP32-only)");
}

void ensure32(Tensor& t, const Tensor& like, int rows, int cols) {
    t.device = like.device;
    ensure(t, rows, cols, Dtype::FP32);
}

std::int32_t i32(long long v) { return static_cast<std::int32_t>(v); }

const void* off(const void* p, std::uint64_t bytes) { return static_cast<const char*>(p) + bytes; }

MirKey spectral_key(std::uint32_t code, std::uint8_t flags) {
    return MirKey{MirKind::Spectral, code, Dtype::FP32, Dtype::FP32, 1, Dtype::FP32, flags};
}

void run_spectral(const char* op, Device dev, std::uint32_t code, std::uint8_t flags, std::uint64_t items,
                  std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
                  std::initializer_list<float> flts = {}) {
    if (items == 0) return;
    launch_args(launch_1d(op, dev, spectral_key(code, flags),
                          kernels::groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kSpectralBlock)),
                ptrs, ints, flts);
}

// log2 n_fft when a frame fits one workgroup's FFT (12 bytes of shared memory
// a point: the complex frame and the twiddles), else 0 (the basis GEMM).
int frame_fft_log(Device dev, int n_fft) {
    int max_log = 0;
    while ((12u << (max_log + 1)) <= caps(dev).shared_bytes) ++max_log;
    return kernels::frame_fft_log(n_fft, std::min(max_log, static_cast<int>(kernels::kFrameFftMaxLog)));
}

// SP_STFT_FFT / SP_ISTFT_FFT: one workgroup a frame.
void run_frame_fft(const char* op, Device dev, std::uint32_t code, int logn, std::uint32_t frames,
                   std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
                   std::initializer_list<float> flts) {
    if (frames == 0) return;
    Launch l = launch_1d(op, dev, spectral_key(code, static_cast<std::uint8_t>(logn)),
                         std::min(frames, kernels::kFrameFftGridX));
    l.grid.y = (frames + l.grid.x - 1) / l.grid.x;
    launch_args(l, ptrs, ints, flts);
}

struct Basis {
    std::uint32_t mode = BASIS_R2C;
    int L = 1, sign = -1, tofs = 0;
    float scale = 1.0f;
    bool weights = false;
    const void* win = nullptr;
};

// Y[z](R, rows) = X[z](R, cols) B^T for z < batch, B the basis; X rows lda
// apart (they may overlap: STFT frames), batches sa / sc elements apart.
void dft_gemm(Device dev, const Basis& bs, const void* x, int R, int cols, int lda, long long sa, int batch, void* y,
              int rows, int ldc, long long sc, const char* op) {
    if (R == 0 || rows == 0 || batch == 0) return;
    if (cols == 0) fail(op, "empty transform");
    const long long kMaxBasis = 16LL << 20;
    const int chunk = static_cast<int>(std::max<long long>(1, std::min<long long>(rows, kMaxBasis / cols)));
    Tensor B = Tensor::empty_on(dev, chunk, cols, Dtype::FP32);
    const std::uint8_t flags =
        static_cast<std::uint8_t>((bs.mode & 0x3u) | (bs.weights ? 4u : 0u) | (bs.win ? 8u : 0u));
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int nr = std::min(chunk, rows - r0);
        run_spectral(op, dev, SP_BASIS, flags, std::uint64_t(nr) * cols, {bs.win, B.data},
                     {i32(nr), i32(cols), i32(bs.L), i32(bs.tofs), i32(r0), bs.sign}, {bs.scale});
        Gemm g;
        g.op = op;
        g.dev = dev;
        g.a = x;
        g.b = B.data;
        g.c = static_cast<char*>(y) + std::uint64_t(r0) * 4u;
        g.m = R; g.n = nr; g.k = cols;
        g.lda = lda; g.ldb = cols; g.ldc = ldc;
        g.batch = batch; g.sa = sa; g.sb = 0; g.sc = sc;
        gemm(g);
    }
}

// ─── complex elementwise ────────────────────────────────────────────────────

void complex_mul(const Tensor& a, const Tensor& b, Tensor& y) {
    const char* op = "complex_mul";
    need32(op, a, "a");
    need32(op, b, "b");
    need(op, a.rows == b.rows && a.cols == b.cols, "a and b must have identical shape");
    need(op, a.cols % 2 == 0, "cols must be even (interleaved [re,im] layout)");
    ensure32(y, a, a.rows, a.cols);
    if (a.size() == 0) return;
    const std::int32_t n = i32(a.size() / 2);
    run_spectral(op, a.device, SP_CX_MUL, 0, std::uint64_t(n), {a.data, b.data, nullptr, y.data, nullptr}, {n});
}

void complex_mul_backward(const Tensor& a, const Tensor& b, const Tensor& dY, Tensor& dA, Tensor& dB) {
    const char* op = "complex_mul_backward";
    for (const Tensor* t : std::initializer_list<const Tensor*>{&a, &b, &dY, &dA, &dB}) need32(op, *t, "every operand");
    need(op, a.rows == b.rows && a.cols == b.cols, "a and b must have identical shape");
    need(op, dY.rows == a.rows && dY.cols == a.cols, "dY must match a / b shape");
    need(op, dA.rows == a.rows && dA.cols == a.cols, "dA must be pre-sized to a's shape");
    need(op, dB.rows == a.rows && dB.cols == a.cols, "dB must be pre-sized to b's shape");
    if (a.size() == 0) return;
    const std::int32_t n = i32(a.size() / 2);
    run_spectral(op, a.device, SP_CX_MUL_BWD, 0, std::uint64_t(n), {a.data, b.data, dY.data, dA.data, dB.data}, {n});
}

void complex_unary(const char* op, std::uint32_t code, const Tensor& z, Tensor& y) {
    need32(op, z, "z");
    need(op, z.cols % 2 == 0, "z.cols must be even (interleaved [re,im] layout)");
    ensure32(y, z, z.rows, z.cols / 2);
    if (z.size() == 0) return;
    const std::int32_t n = i32(z.size() / 2);
    run_spectral(op, z.device, code, 0, std::uint64_t(n), {z.data, nullptr, nullptr, y.data, nullptr}, {n});
}

void complex_abs(const Tensor& z, Tensor& y) { complex_unary("complex_abs", SP_CX_ABS, z, y); }
void complex_angle(const Tensor& z, Tensor& y) { complex_unary("complex_angle", SP_CX_ANGLE, z, y); }

void complex_abs_backward(const Tensor& z, const Tensor& dY, Tensor& dZ) {
    const char* op = "complex_abs_backward";
    need32(op, z, "z");
    need32(op, dY, "dY");
    need(op, z.cols % 2 == 0, "z.cols must be even (interleaved [re,im] layout)");
    need(op, dY.rows == z.rows && dY.cols == z.cols / 2, "dY must be the real (R, C) magnitude grad");
    ensure32(dZ, z, z.rows, z.cols);
    if (z.size() == 0) return;
    const std::int32_t n = i32(z.size() / 2);
    run_spectral(op, z.device, SP_CX_ABS_BWD, 0, std::uint64_t(n), {z.data, dY.data, nullptr, dZ.data, nullptr}, {n});
}

void complex_from_polar(const Tensor& mag, const Tensor& phase, Tensor& y) {
    const char* op = "complex_from_polar";
    need32(op, mag, "mag");
    need32(op, phase, "phase");
    need(op, mag.rows == phase.rows && mag.cols == phase.cols, "mag and phase must have identical shape");
    ensure32(y, mag, mag.rows, 2 * mag.cols);
    if (mag.size() == 0) return;
    const std::int32_t n = i32(mag.size());
    run_spectral(op, mag.device, SP_CX_POLAR, 0, std::uint64_t(n), {mag.data, phase.data, nullptr, y.data, nullptr},
                 {n});
}

// ─── fft family ─────────────────────────────────────────────────────────────

void c2c(const char* op, const Tensor& x, Tensor& y, int sign) {
    need32(op, x, "x");
    need(op, x.cols % 2 == 0, "x.cols must be even (interleaved [re,im] layout)");
    ensure32(y, x, x.rows, x.cols);
    if (x.size() == 0) return;
    need(op, x.data != y.data, "x and y must not alias");
    const int N = x.cols / 2;
    Basis b;
    b.mode = BASIS_C2C; b.L = N; b.sign = sign; b.scale = sign > 0 ? static_cast<float>(1.0 / N) : 1.0f;
    dft_gemm(x.device, b, x.data, x.rows, x.cols, x.cols, 0, 1, y.data, x.cols, x.cols, 0, op);
}

void fft(const Tensor& x, Tensor& y) { c2c("fft", x, y, -1); }
void ifft(const Tensor& x, Tensor& y) { c2c("ifft", x, y, +1); }

void rfft(const Tensor& x, Tensor& y) {
    const char* op = "rfft";
    need32(op, x, "x");
    const int L = x.cols;
    need(op, L >= 1, "signal length L (x.cols) must be >= 1");
    const int C = L / 2 + 1;
    ensure32(y, x, x.rows, 2 * C);
    if (x.size() == 0) return;
    Basis b;
    b.mode = BASIS_R2C; b.L = L; b.sign = -1;
    dft_gemm(x.device, b, x.data, x.rows, L, L, 0, 1, y.data, 2 * C, 2 * C, 0, op);
}

void irfft(const Tensor& x, int L, Tensor& y) {
    const char* op = "irfft";
    need32(op, x, "x");
    need(op, x.cols % 2 == 0, "x.cols must be even (interleaved [re,im] layout)");
    need(op, L >= 1, "output length L must be >= 1");
    const int C = x.cols / 2;
    need(op, C == L / 2 + 1, "half-spectrum bin count must equal L/2+1");
    ensure32(y, x, x.rows, L);
    if (x.size() == 0) return;
    Basis b;
    b.mode = BASIS_C2R; b.L = L; b.sign = +1; b.weights = true; b.scale = static_cast<float>(1.0 / L);
    dft_gemm(x.device, b, x.data, x.rows, 2 * C, 2 * C, 0, 1, y.data, L, L, 0, op);
}

void rfft_backward(const Tensor& dY, int L, Tensor& dX) {
    const char* op = "rfft_backward";
    need32(op, dY, "dY");
    need(op, dY.cols % 2 == 0, "dY.cols must be even (interleaved [re,im] layout)");
    need(op, L >= 1, "signal length L must be >= 1");
    const int C = dY.cols / 2;
    need(op, C == L / 2 + 1, "dY bin count must equal L/2+1");
    ensure32(dX, dY, dY.rows, L);
    if (dY.size() == 0) return;
    Basis b;
    b.mode = BASIS_C2R; b.L = L; b.sign = +1;
    dft_gemm(dY.device, b, dY.data, dY.rows, 2 * C, 2 * C, 0, 1, dX.data, L, L, 0, op);
}

void irfft_backward(const Tensor& dY, Tensor& dX) {
    const char* op = "irfft_backward";
    need32(op, dY, "dY");
    const int L = dY.cols;
    need(op, L >= 1, "dY length L (dY.cols) must be >= 1");
    const int C = L / 2 + 1;
    ensure32(dX, dY, dY.rows, 2 * C);
    if (dY.size() == 0) return;
    Basis b;
    b.mode = BASIS_R2C; b.L = L; b.sign = -1; b.weights = true; b.scale = static_cast<float>(1.0 / L);
    dft_gemm(dY.device, b, dY.data, dY.rows, L, L, 0, 1, dX.data, 2 * C, 2 * C, 0, op);
}

// ─── STFT ───────────────────────────────────────────────────────────────────

struct Geom {
    int bins, frames, padded_len, pad_lo;
};

Geom geometry(const char* op, int N, int signal_len, int n_fft, int hop, int win, bool center) {
    need(op, N >= 0, "N must be >= 0");
    need(op, n_fft >= 1, "n_fft must be >= 1");
    need(op, hop >= 1, "hop_length must be >= 1");
    need(op, win >= 1 && win <= n_fft, "win_length must satisfy 1 <= win_length <= n_fft");
    need(op, signal_len >= 1, "signal_len must be >= 1");
    Geom g;
    g.bins = n_fft / 2 + 1;
    g.pad_lo = (n_fft - win) / 2;
    if (center) {
        need(op, signal_len >= n_fft / 2 + 1, "center=true needs signal_len >= n_fft/2 + 1");
        g.padded_len = signal_len + n_fft;
        g.frames = 1 + signal_len / hop;
    } else {
        need(op, signal_len >= n_fft, "center=false needs signal_len >= n_fft");
        g.padded_len = signal_len;
        g.frames = 1 + (signal_len - n_fft) / hop;
    }
    return g;
}

void check_window(const char* op, const Tensor& window, int win) {
    need32(op, window, "window");
    need(op, window.rows == 1 && window.cols == win, "window must be a (1, win_length) tensor");
}

float norm_of(bool normalized, int n_fft) {
    return normalized ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_fft))) : 1.0f;
}

float inv_scale(bool normalized, int n_fft) {
    return static_cast<float>((normalized ? std::sqrt(static_cast<double>(n_fft)) : 1.0) / n_fft);
}

void stft(const Tensor& signal, const Tensor& window, int N, int n_fft, int hop, int win, bool center,
          bool normalized, Tensor& spec) {
    const char* op = "stft";
    need32(op, signal, "signal");
    check_window(op, window, win);
    need(op, signal.rows == N, "signal.rows must equal N");
    const int L = signal.cols;
    const Geom g = geometry(op, N, L, n_fft, hop, win, center);
    ensure32(spec, signal, N * g.frames, 2 * g.bins);
    if (N == 0) return;
    const Device dev = signal.device;
    Tensor padded;
    const void* base = signal.data;
    if (center) {
        padded = Tensor::empty_on(dev, N, g.padded_len, Dtype::FP32);
        audio_pad1d(signal, N, L, n_fft / 2, n_fft - n_fft / 2, 1, padded);
        base = padded.data;
    }
    const float norm = norm_of(normalized, n_fft);
    if (const int logn = frame_fft_log(dev, n_fft); logn > 0) {
        run_frame_fft(op, dev, SP_STFT_FFT, logn, static_cast<std::uint32_t>(N * g.frames),
                      {base, window.data, spec.data},
                      {i32(hop), i32(win), i32(g.pad_lo), i32(g.bins), i32(g.frames), i32(g.padded_len),
                       i32(N * g.frames)},
                      {norm});
        return;
    }
    Basis b;
    b.mode = BASIS_R2C; b.L = n_fft; b.sign = -1; b.tofs = g.pad_lo; b.win = window.data; b.scale = norm;
    dft_gemm(dev, b, off(base, std::uint64_t(g.pad_lo) * 4u), g.frames, win, hop, g.padded_len, N, spec.data,
             2 * g.bins, 2 * g.bins, static_cast<long long>(g.frames) * 2 * g.bins, op);
}

void stft_backward(const Tensor& dSpec, const Tensor& window, int N, int signal_len, int n_fft, int hop, int win,
                   bool center, bool normalized, Tensor& dSignal) {
    const char* op = "stft_backward";
    need32(op, dSpec, "dSpec");
    check_window(op, window, win);
    const Geom g = geometry(op, N, signal_len, n_fft, hop, win, center);
    need(op, dSpec.rows == N * g.frames && dSpec.cols == 2 * g.bins, "dSpec shape must match the stft output shape");
    ensure32(dSignal, dSpec, N, signal_len);
    if (N == 0) return;
    const Device dev = dSpec.device;
    // G (N frames, win) = per frame, window * Re(+1 DFT of the zero-padded dSpec) * norm.
    Tensor G = Tensor::empty_on(dev, N * g.frames, win, Dtype::FP32);
    Basis b;
    b.mode = BASIS_C2R; b.L = n_fft; b.sign = +1; b.tofs = g.pad_lo; b.win = window.data;
    b.scale = norm_of(normalized, n_fft);
    dft_gemm(dev, b, dSpec.data, N * g.frames, 2 * g.bins, 2 * g.bins, 0, 1, G.data, win, win, 0, op);
    run_spectral(op, dev, SP_STFT_ADJ, static_cast<std::uint8_t>(center ? 1u : 0u), std::uint64_t(N) * signal_len,
                 {G.data, dSignal.data},
                 {i32(N), i32(signal_len), i32(g.frames), i32(hop), i32(g.pad_lo), i32(win), i32(n_fft / 2),
                  i32(g.padded_len)});
}

void istft(const Tensor& spec, const Tensor& window, int N, int signal_len, int n_fft, int hop, int win, bool center,
           bool normalized, Tensor& signal) {
    const char* op = "istft";
    need32(op, spec, "spec");
    check_window(op, window, win);
    const Geom g = geometry(op, N, signal_len, n_fft, hop, win, center);
    need(op, spec.rows == N * g.frames && spec.cols == 2 * g.bins, "spec shape must match the stft output shape");
    ensure32(signal, spec, N, signal_len);
    if (N == 0) return;
    const Device dev = spec.device;
    // F (N frames, win) = window * irfft(spec * norm) over the window's span.
    Tensor F = Tensor::empty_on(dev, N * g.frames, win, Dtype::FP32);
    const float scale = inv_scale(normalized, n_fft);
    if (const int logn = frame_fft_log(dev, n_fft); logn > 0) {
        run_frame_fft(op, dev, SP_ISTFT_FFT, logn, static_cast<std::uint32_t>(N * g.frames),
                      {spec.data, window.data, F.data}, {i32(win), i32(g.pad_lo), i32(g.bins), i32(N * g.frames)},
                      {scale});
    } else {
        Basis b;
        b.mode = BASIS_C2R; b.L = n_fft; b.sign = +1; b.tofs = g.pad_lo; b.win = window.data; b.weights = true;
        b.scale = scale;
        dft_gemm(dev, b, spec.data, N * g.frames, 2 * g.bins, 2 * g.bins, 0, 1, F.data, win, win, 0, op);
    }
    run_spectral(op, dev, SP_OLA, 0, std::uint64_t(N) * signal_len, {F.data, window.data, signal.data},
                 {i32(N), i32(signal_len), i32(g.frames), i32(hop), i32(g.pad_lo), i32(win),
                  center ? i32(n_fft / 2) : 0, i32(g.padded_len)});
}

void istft_backward(const Tensor& dSignal, const Tensor& window, int N, int signal_len, int n_fft, int hop, int win,
                    bool center, bool normalized, Tensor& dSpec) {
    const char* op = "istft_backward";
    need32(op, dSignal, "dSignal");
    need(op, dSignal.rows == N && dSignal.cols == signal_len, "dSignal must be a (N, signal_len) tensor");
    check_window(op, window, win);
    const Geom g = geometry(op, N, signal_len, n_fft, hop, win, center);
    ensure32(dSpec, dSignal, N * g.frames, 2 * g.bins);
    if (N == 0) return;
    const Device dev = dSignal.device;
    Tensor gacc = Tensor::empty_on(dev, N, g.padded_len, Dtype::FP32);
    run_spectral(op, dev, SP_ISTFT_ADJ, 0, std::uint64_t(N) * g.padded_len, {dSignal.data, window.data, gacc.data},
                 {i32(N), i32(signal_len), i32(g.frames), i32(hop), i32(g.pad_lo), i32(win),
                  center ? i32(n_fft / 2) : 0, i32(g.padded_len)});
    Basis b;
    b.mode = BASIS_R2C; b.L = n_fft; b.sign = -1; b.tofs = g.pad_lo; b.win = window.data; b.weights = true;
    b.scale = inv_scale(normalized, n_fft);
    dft_gemm(dev, b, off(gacc.data, std::uint64_t(g.pad_lo) * 4u), g.frames, win, hop, g.padded_len, N, dSpec.data,
             2 * g.bins, 2 * g.bins, static_cast<long long>(g.frames) * 2 * g.bins, op);
}

}  // namespace

void fill_vtable_spectral(detail::OpsVTable& v) {
    fill(v.complex_mul, &complex_mul);
    fill(v.complex_mul_backward, &complex_mul_backward);
    fill(v.complex_abs, &complex_abs);
    fill(v.complex_abs_backward, &complex_abs_backward);
    fill(v.complex_angle, &complex_angle);
    fill(v.complex_from_polar, &complex_from_polar);
    fill(v.fft, &fft);
    fill(v.ifft, &ifft);
    fill(v.rfft, &rfft);
    fill(v.irfft, &irfft);
    fill(v.rfft_backward, &rfft_backward);
    fill(v.irfft_backward, &irfft_backward);
    fill(v.stft, &stft);
    fill(v.stft_backward, &stft_backward);
    fill(v.istft, &istft);
    fill(v.istft_backward, &istft_backward);
}

}  // namespace brotensor::gpu
