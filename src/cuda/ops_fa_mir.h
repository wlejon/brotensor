#pragma once

#include <brotensor/tensor.h>

#include <cstdint>

namespace brotensor::detail::cuda {

enum FaMode : std::uint32_t {
    kFaModeRows = 0,
    kFaModeVarlen = 1,
    kFaModePacked = 2,
    kFaModeLen = 3,
};

// Dispatch row-wise flash-attention forward via MirKind::FaRows
// (plus MirKind::FaCombine when split-K is enabled).
void dispatch_fa_rows(FaMode mode, Dtype dt, const Device& dev,
                      const void* q, const void* k, const void* v, void* o,
                      const float* mask, const std::int32_t* aux, const std::int32_t* aux2,
                      int lq, int lk, int ldq, int ldk, int ldo,
                      int hq, int hkv, int hd,
                      int window, bool causal, bool maskpos, int nseq, int q_offset,
                      float softcap);


}  // namespace brotensor::detail::cuda
