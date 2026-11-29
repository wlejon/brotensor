#pragma once

// Single-source MIR builder for FP32 LSTM training pointwise steps (forward &
// backward pre-activation gradients / cell carry).

#include "mir_common.h"

namespace brotensor::kernels {

// Params: (gates, c, y, bhh, c0, dy, dz, dh, dc, b, h, row0).
brass::Function* build_lstm_mir(brass::Module& mod, std::uint32_t mode, bool has_bhh, bool has_c0);

// LS_STEP, lstm_recurrence's step: a warp a hidden unit (kLstmStepBlock / 32
// units a block), grid.y the direction (0 forward from t = 0, 1 reverse from
// T-1). Reads h_{t-1} from y's previous row (h0 = c0 = 0 at step 0), writes
// h_t into row t at column 0 or H, carries c in cell (2H FP32).
// Params: (gates_f, whh_f, gates_r, whh_r, y, cell, T, H, step, ldy).
inline constexpr std::uint32_t kLstmStepBlock = 256;
inline constexpr std::uint32_t kLstmStepOp = 2;  // LS_STEP
brass::Function* build_lstm_step_mir(brass::Module& mod, Dtype dt);

// The whole recurrence in one launch (CUDA): a warp a hidden unit as in
// LS_STEP, its four W_hh rows held in registers (ni = ceil(H / 32) a lane
// and gate) and c in a register, the steps looped in the kernel. After
// each step a direction's blocks meet at a grid barrier, counter bar[dir]
// (zeroed before the launch), so every block of the grid must be resident
// at once: the host launches at most one block an SM.
// Params: (gates_f, whh_f, gates_r, whh_r, y, bar, T, H, ldy).
inline constexpr std::uint32_t kLstmPersistOp = 3;
brass::Function* build_lstm_persist_mir(brass::Module& mod, Dtype dt, std::uint32_t ni);

}  // namespace brotensor::kernels
