#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>

#include <cstdint>

namespace brotensor::kernels {

inline constexpr std::uint32_t kSpectralBlock = 256;
// SP_STFT_FFT / SP_ISTFT_FFT hold 3 n_fft floats in shared memory (frame +
// twiddles): n_fft <= 4096 stays within 48 KB.
inline constexpr std::uint32_t kFrameFftMaxLog = 12;
// Their grid: x = min(rows, kFrameFftGridX), y = ceil(rows / x); the frame
// is ctaid.x + kFrameFftGridX ctaid.y (Vulkan caps a grid dimension at 65535).
inline constexpr std::uint32_t kFrameFftGridX = 65535;

// log2 n_fft when STFT / iSTFT frames take the block FFT (a power of two up
// to 2^max_log), else 0 (the DFT GEMM). Metal's 32 KB of threadgroup memory
// holds up to 2^11.
inline int frame_fft_log(int n_fft, int max_log = static_cast<int>(kFrameFftMaxLog)) {
    if (n_fft < 2 || (n_fft & (n_fft - 1)) != 0) return 0;
    int l = 0;
    while ((1 << l) < n_fft) ++l;
    return l <= max_log ? l : 0;
}

// Builds a brass::Function for SP_BASIS .. SP_ISTFT_FFT from op_codes.h.
// The FFT ops run one kSpectralBlock-thread block a frame (grid.x = rows).
// aux0: BASIS_* mode (SP_BASIS), center (SP_STFT_ADJ) or log2 n_fft (SP_*_FFT).
// aux1: weights (SP_BASIS); aux2: has_window (SP_BASIS).
brass::Function* build_spectral_mir(brass::Module& mod, std::uint32_t op, std::uint32_t aux0, bool aux1, bool aux2);

}  // namespace brotensor::kernels
