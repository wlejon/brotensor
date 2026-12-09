#include "mir_key.h"

#include "mir_common.h"
#include "../vulkan/shaders/op_codes.h"

#include "mir_attn_small.h"
#include "mir_audio.h"
#include "mir_conv_aux.h"
#include "mir_conv_cm.h"
#include "mir_conv_direct.h"
#include "mir_conv_igemm_f32.h"
#include "mir_conv_igemm_mma.h"
#include "mir_conv_int8w.h"
#include "mir_conv_mma.h"
#include "mir_copy.h"
#include "mir_decode_gqa.h"
#include "mir_delta.h"
#include "mir_dft64.h"
#include "mir_diffusion.h"
#include "mir_elementwise.h"
#include "mir_fa_aux.h"
#include "mir_fa_bwd.h"
#include "mir_fa_bwd_cm.h"
#include "mir_fa_cm.h"
#include "mir_fa_fused_mma.h"
#include "mir_fa_packed_mma.h"
#include "mir_fa_rows.h"
#include "mir_fa_varlen_f32.h"
#include "mir_filtered_lrelu.h"
#include "mir_gemm_cm.h"
#include "mir_gemm_mma.h"
#include "mir_gemm_mma_nn.h"
#include "mir_gemm_quant_mma.h"
#include "mir_gemm_simt.h"
#include "mir_gemm_skinny.h"
#include "mir_gemm_splitk.h"
#include "mir_gemv.h"
#include "mir_gemv_q.h"
#include "mir_gnorm.h"
#include "mir_linear_bwd.h"
#include "mir_lstm.h"
#include "mir_misc.h"
#include "mir_norm.h"
#include "mir_quant_helpers.h"
#include "mir_reduce.h"
#include "mir_remap.h"
#include "mir_resample.h"
#include "mir_resample_bwd.h"
#include "mir_rope.h"
#include "mir_scatter.h"
#include "mir_select.h"
#include "mir_spectral.h"
#include "mir_topk.h"
#include "mir_vision.h"
#include "mir_xent.h"

#include <stdexcept>
#include <string>

namespace brotensor::kernels {

namespace {

bool bit(const MirKey& k, unsigned m) { return (k.flags & m) != 0; }

Function* build_gemm_mma(Module& mod, const MirKey& k) {
    GemmMmaSpec spec;
    spec.dt = k.dt0;
    spec.cfg = static_cast<std::uint8_t>(k.op & 0x0fu);
    spec.epi = static_cast<std::uint8_t>((k.op >> 4) & 0x0fu);
    spec.act = static_cast<std::uint8_t>((k.op >> 8) & 0x0fu);
    spec.has_bias = bit(k, 1u);
    spec.has_partial = bit(k, 2u);
    spec.aligned_mnk = bit(k, 4u);
    spec.swizzle_l2 = bit(k, 8u);
    spec.fast_accum = bit(k, 16u);
    spec.batched = bit(k, 32u);
    spec.strided = bit(k, 64u);
    spec.f32_out = bit(k, 128u);
    return build_gemm_mma_mir(mod, spec);
}

Function* build_gemm_cm(Module& mod, const MirKey& k) {
    GemmCmSpec s;
    s.dt_a = k.dt0;
    s.dt_b = k.dt1;
    s.dt_c = k.dt2;
    s.cfg_idx = k.op & 3u;
    s.epi = (k.op >> 4) & 0x0fu;
    s.act = (k.op >> 8) & 0x0fu;
    s.qb = (k.op >> 12) & 0x0fu;
    s.ta = bit(k, 1u);
    s.nb = bit(k, 2u);
    s.vec = bit(k, 4u);
    s.direct = bit(k, 8u);
    s.has_bias = bit(k, 16u);
    s.scale_a = bit(k, 32u);
    s.swizzle = bit(k, 64u);
    return build_gemm_cm_mir(mod, s);
}

Function* build_conv_cm(Module& mod, const MirKey& k) {
    const auto byte = [&](int sh) -> int { return static_cast<int>((k.aux >> (sh * 8)) & 0xffu); };
    ConvCmSpec s;
    s.dt = k.dt0;
    s.cfg_idx = k.op & 3u;
    s.act = (k.op >> 4) & 0x0fu;
    s.bvec = (k.op >> 8) & 0x03u;
    s.qa = (k.op >> 12) & 0x0fu;
    s.avec = bit(k, 1u);
    s.direct = bit(k, 2u);
    s.has_bias = bit(k, 4u);
    s.rowch = bit(k, 8u);
    s.accum = bit(k, 16u);
    s.kh = byte(0);
    s.kw = byte(1);
    s.sh = byte(2);
    s.sw = byte(3);
    s.ph = byte(4);
    s.pw = byte(5);
    s.dh = byte(6);
    s.dw = byte(7);
    return build_conv_cm_mir(mod, s);
}

Function* build_fa_cm(Module& mod, const MirKey& k) {
    FaCmSpec s;
    s.dt = k.dt0;
    s.hd = k.op & 0xffffu;
    s.bc = (k.op >> 16) & 0xffu;
    s.mode = (k.op >> 24) & 0x0fu;
    s.nsg = k.lanes;
    s.has_mask = bit(k, 1u);
    s.vec = bit(k, 2u);
    s.direct = bit(k, 4u);
    s.split = bit(k, 8u);
    s.head_swizzle = bit(k, 16u);
    s.has_softcap = bit(k, 32u);
    return build_fa_cm_mir(mod, s);
}

Function* build_fa_bwd_cm(Module& mod, const MirKey& k) {
    FaBwdCmSpec s;
    s.dt = k.dt0;
    s.hd = k.op & 0xffffu;
    s.bn = (k.op >> 16) & 0xffu;
    s.mode = (k.op >> 24) & 0x0fu;
    s.pass = (k.op >> 28) & 0x03u;
    s.nsg = k.lanes;
    s.has_mask = bit(k, 1u);
    s.vec = bit(k, 2u);
    s.areg = bit(k, 4u);
    s.agnostic = bit(k, 8u);
    return build_fa_bwd_cm_mir(mod, s);
}

Function* build_gemm_family(Module& mod, const MirKey& k) {
    switch (k.kind) {
        case MirKind::GemmMma:
            return build_gemm_mma(mod, k);
        case MirKind::GemmSplitkReduce: {
            GemmSplitkSpec spec;
            spec.dt = k.dt0;
            spec.epi = static_cast<std::uint8_t>(k.op & 0x0fu);
            spec.act = static_cast<std::uint8_t>((k.op >> 4) & 0x0fu);
            spec.has_bias = bit(k, 1u);
            return build_gemm_splitk_reduce_mir(mod, spec);
        }
        case MirKind::GemmSkinny: {
            GemmSkinnySpec spec;
            spec.dt = k.dt0;
            spec.nt = static_cast<std::uint8_t>(k.op & 0x0fu);
            spec.epi = static_cast<std::uint8_t>((k.op >> 4) & 0x0fu);
            spec.act = static_cast<std::uint8_t>((k.op >> 8) & 0x0fu);
            spec.has_bias = bit(k, 1u);
            spec.has_partial = bit(k, 2u);
            return build_gemm_skinny_mir(mod, spec);
        }
        case MirKind::LinearBwd:
            return build_linear_bwd_mir(mod, k.op, k.dt0);
        case MirKind::GemmMmaNn: {
            GemmMmaNnSpec spec;
            spec.dt = k.dt0;
            spec.cfg = static_cast<std::uint8_t>(k.op & 0x0fu);
            spec.aligned_mnk = bit(k, 1u);
            spec.swizzle_l2 = bit(k, 2u);
            spec.batched = bit(k, 4u);
            spec.strided = bit(k, 8u);
            spec.f32_out = bit(k, 16u);
            return build_gemm_mma_nn_mir(mod, spec);
        }
        case MirKind::GemmQuantMma: {
            GemmQuantMmaSpec spec;
            spec.fmt = static_cast<std::uint8_t>(k.op & 0x0fu);
            spec.cfg = static_cast<std::uint8_t>((k.op >> 4) & 0x0fu);
            spec.dt = k.dt0;
            spec.has_bias = bit(k, 1u);
            spec.aligned_mnk = bit(k, 2u);
            spec.swizzle_l2 = bit(k, 4u);
            return build_gemm_quant_mma_mir(mod, spec);
        }
        case MirKind::Conv2dInt8wMma:
            return build_conv2d_int8w_mma_mir(mod, static_cast<std::uint8_t>(k.op & 0x0fu), bit(k, 1u),
                                              bit(k, 2u));
        case MirKind::Int8QuantAux:
            return (k.op == 0u) ? build_matmul_int8w_fp16_mir(mod)
                                : build_conv2d_int8w_fallback_mir(mod, bit(k, 1u));
        case MirKind::Conv2dMma: {
            Conv2dMmaSpec spec;
            spec.dt = k.dt0;
            spec.shape_id = static_cast<std::uint8_t>(k.op & 0x0fu);
            spec.cfg = static_cast<std::uint8_t>((k.op >> 4) & 0x0fu);
            spec.has_bias = bit(k, 1u);
            spec.aligned_k8 = bit(k, 2u);
            spec.split_k = bit(k, 4u);
            return build_conv2d_mma_mir(mod, spec);
        }
        case MirKind::Conv2dIgemmF32:
            if (k.op == 1u) {
                return build_conv2d_igemm_mma_mir(mod, bit(k, 1u), bit(k, 2u), bit(k, 8u) ? 1 : 0, bit(k, 16u),
                                                  bit(k, 32u));
            }
            return build_conv2d_igemm_f32_mir(mod, bit(k, 1u), bit(k, 2u), bit(k, 4u));
        case MirKind::DecodeGqa:
            return build_decode_gqa_mir(mod, k.op, k.dt0, k.flags);
        case MirKind::FaFusedMma: {
            FaFusedMmaSpec spec;
            spec.dt = k.dt0;
            spec.hd = k.op;
            spec.causal = bit(k, 1u);
            spec.has_mask = bit(k, 2u);
            spec.is_split = bit(k, 4u);
            return build_fa_fused_mma_mir(mod, spec);
        }
        case MirKind::FaPackedMma:
            return build_fa_packed_mma_mir(mod, k.dt0);
        case MirKind::FaVarlenF32:
            return build_fa_varlen_f32_mir(mod);
        case MirKind::FaAux:
            return build_fa_aux_mir(mod, k.op, k.dt0, k.flags);
        case MirKind::GemmCm:
            return build_gemm_cm(mod, k);
        case MirKind::ConvCm:
            return build_conv_cm(mod, k);
        case MirKind::FaCm:
            return build_fa_cm(mod, k);
        case MirKind::FaBwdCm:
            return build_fa_bwd_cm(mod, k);
        default:
            throw std::runtime_error("brotensor: build_mir: unhandled MirKind " +
                                     std::to_string(static_cast<unsigned>(k.kind)));
    }
}

Function* build_matmul_family(Module& mod, const MirKey& k) {
    switch (k.kind) {
        case MirKind::ConvDirect:
            return build_conv_direct_mir(mod, k.op, k.dt0, k.flags != 0);
        case MirKind::GemmRowscale:
            return build_gemm_rowscale_mir(mod, k.dt0, bit(k, 1u), bit(k, 2u));
        case MirKind::WqRows:
            return build_wq_rows_mir(mod, k.op, k.dt0, k.flags != 0);
        case MirKind::Dequant:
            return build_dequant_mir(mod, k.op, k.flags != 0);
        case MirKind::Gemv:
            if (bit(k, 4u)) {
                return build_gemv_nn_mir(mod, k.dt0, k.dt1, k.dt2, k.op & 0x0fu, (k.op >> 8) & 0x0fu, bit(k, 1u),
                                         bit(k, 2u));
            }
            return build_gemv_mir(mod, k.dt0, k.dt1, k.dt2, k.op & 0x0fu, (k.op >> 4) & 0x0fu,
                                  (k.op >> 8) & 0x0fu, bit(k, 1u), bit(k, 2u));
        case MirKind::GemmSimt: {
            const auto dt_bias = static_cast<Dtype>((k.op >> 8) & 0xffu);
            return build_gemm_simt_mir(mod, k.dt0, k.dt1, k.dt2, dt_bias, bit(k, 1u), k.op & 0x0fu,
                                       (k.op >> 4) & 0x0fu, bit(k, 2u), bit(k, 4u), bit(k, 8u));
        }
        case MirKind::ConvSimt: {
            const auto byte = [&](int s) -> int { return static_cast<int>((k.aux >> (s * 8)) & 0xffu); };
            return build_conv_simt_mir(mod, k.dt0, bit(k, 1u), bit(k, 2u), bit(k, 4u), byte(0), byte(1),
                                       byte(2), byte(3), byte(4), byte(5), byte(6), byte(7), k.op & 0x0fu);
        }
        case MirKind::GemvQ: {
            const std::uint32_t fmt = k.op & 0x0fu;
            const std::uint32_t mb = (k.op >> 4) & 0x0fu;
            const std::uint32_t unr = (k.op >> 8) & 0x0fu;
            const std::uint32_t nr = (k.op >> 12) & 0x0fu;
            const std::uint32_t act = (k.op >> 16) & 0x0fu;
            const std::uint32_t epi = (k.op >> 20) & 0x0fu;
            return build_gemv_q_mir(mod, k.dt0, fmt, mb, k.lanes, bit(k, 1u), bit(k, 2u), unr, nr, act, epi);
        }
        case MirKind::FaRows:
            return build_fa_rows_mir(mod, k.dt0, k.op, k.lanes, static_cast<std::uint32_t>(k.aux), bit(k, 1u),
                                     bit(k, 2u), bit(k, 4u), bit(k, 8u), bit(k, 16u));
        case MirKind::FaBwd: {
            const std::uint32_t hd = k.op & 0xffffu;
            const std::uint32_t hdp = (k.op >> 16) & 0xffffu;
            const std::uint32_t br = static_cast<std::uint32_t>(k.aux & 0xffffu);
            const std::uint32_t bc = static_cast<std::uint32_t>((k.aux >> 16) & 0xffffu);
            const std::uint32_t mode = k.flags & 0x0fu;
            const bool has_mask = bit(k, 0x10u);
            const std::uint32_t pass = (k.flags >> 5) & 0x01u;
            return build_fa_bwd_mir(mod, k.dt0, k.lanes, hd, hdp, br, bc, mode, has_mask, pass);
        }
        case MirKind::FilteredLrelu:
            return build_filtered_lrelu_mir(mod, k.op, k.dt0, bit(k, 1u), bit(k, 2u), k.aux);
        case MirKind::ConvAux:
            return build_conv_aux_mir(mod, k.op, k.dt0, k.flags);
        case MirKind::Dft64:
            return build_dft64_mir(mod, k.op, bit(k, 1u), bit(k, 2u));
        default:
            return build_gemm_family(mod, k);
    }
}

}  // namespace

Function* build_mir(Module& mod, const MirKey& k) {
    switch (k.kind) {
        case MirKind::Unary:      return build_unary_mir(mod, k.op, k.dt0, k.lanes);
        case MirKind::Binary:     return build_binary_mir(mod, k.op, k.dt0, k.dt1, k.lanes);
        case MirKind::ActBwd:     return build_act_bwd_mir(mod, k.op, k.dt0, k.lanes);
        case MirKind::Bias:       return build_bias_mir(mod, k.op, k.dt0, k.lanes);
        case MirKind::Cast:       return build_cast_mir(mod, k.dt0, k.dt1, k.lanes);
        case MirKind::Glu:        return build_glu_mir(mod, k.op, k.dt0, k.dt1, k.lanes);
        case MirKind::Rowvec:     return build_rowvec_mir(mod, k.op, k.dt0, k.lanes);
        case MirKind::SumRows:    return build_sum_rows_mir(mod, k.dt0, k.lanes, k.op == 1u);
        case MirKind::ArgmaxRows: return build_argmax_rows_mir(mod, k.dt0, k.flags != 0, k.lanes);
        case MirKind::SumCols:    return build_sum_cols_mir(mod, k.dt0, k.lanes);
        case MirKind::Norm:
            return build_norm_mir(mod, k.op, k.dt0, k.dt1, k.dt2, NormMirFlags::unpack(k.flags), k.lanes);
        case MirKind::Rope:       return build_rope_mir(mod, k.op, k.flags != 0, k.dt0);
        case MirKind::FillBytes:  return build_fill_bytes_mir(mod);
        case MirKind::Copy2d:     return build_copy2d_mir(mod, static_cast<int>(k.op), k.lanes);
        case MirKind::Transpose:  return build_transpose_mir(mod, static_cast<int>(k.op));
        case MirKind::ScatterAdd: return build_scatter_add_mir(mod, k.op, k.dt0);
        case MirKind::Gnorm:      return build_gnorm_mir(mod, k.op, k.dt0, k.flags != 0, k.lanes);
        case MirKind::Bnorm:      return build_bnorm_mir(mod, k.op);
        case MirKind::Sampler:    return build_sampler_mir(mod, k.op, k.dt0, k.dt1, k.lanes);
        case MirKind::Philox:     return build_philox_mir(mod, k.op);
        case MirKind::Remap:      return build_remap_mir(mod, k.op, k.lanes);
        case MirKind::Resample:
            return build_resample_mir(mod, k.op, k.dt0, bit(k, 1u), static_cast<int>(k.flags >> 1));
        case MirKind::ResampleBwd:
            return build_resample_bwd_mir(mod, k.op, k.dt0, static_cast<std::uint32_t>(k.flags));
        case MirKind::Lstm:
            if (k.op == kLstmStepOp) return build_lstm_step_mir(mod, k.dt0);
            if ((k.op & 0xffu) == kLstmPersistOp) return build_lstm_persist_mir(mod, k.dt0, k.op >> 8);
            return build_lstm_mir(mod, k.op, bit(k, 1u), bit(k, 2u));
        case MirKind::DeltaRule:  return build_delta_rule_mir(mod, k.op, static_cast<std::uint32_t>(k.flags));
        case MirKind::Xent:       return build_xent_mir(mod, k.op, bit(k, 1u), bit(k, 2u));
        case MirKind::Topk:       return build_topk_mir(mod, k.op, k.dt0);
        case MirKind::SelectSample:  return build_select_sample_mir(mod, k.flags != 0);
        case MirKind::SelectCounter: return build_select_counter_mir(mod);
        case MirKind::SelectCommit:  return build_select_commit_mir(mod);
        case MirKind::SelectMd:      return build_select_md_mir(mod, bit(k, 1u), bit(k, 2u), bit(k, 4u));
        case MirKind::Misc:       return build_misc_mir(mod, k.op, k.dt0, k.flags != 0);
        case MirKind::Vision:     return build_vision_mir(mod, k.op, k.dt0, bit(k, 1u), bit(k, 2u));
        case MirKind::Audio:      return build_audio_mir(mod, k.op, k.dt0, k.flags & 0x0fu, bit(k, 0x10u));
        case MirKind::Spectral:
            if (k.op == SP_STFT_FFT || k.op == SP_ISTFT_FFT) {  // flags = log2 n_fft
                return build_spectral_mir(mod, k.op, k.flags, false, false);
            }
            return build_spectral_mir(mod, k.op, k.flags & 0x03u, bit(k, 0x04u), bit(k, 0x08u));
        case MirKind::AttnAux:    return build_attn_aux_mir(mod, k.op, k.dt0, k.flags != 0);
        case MirKind::AttnBwd:    return build_attn_bwd_mir(mod, bit(k, 1u), bit(k, 2u));
        case MirKind::FaCombine:  return build_fa_combine_mir(mod, k.dt0);
        case MirKind::AttnSoftmax:
            return build_attn_softmax_mir(mod, k.dt0, k.op, bit(k, 1u), bit(k, 2u), bit(k, 4u));
        default:
            return build_matmul_family(mod, k);
    }
}

std::uint32_t mir_block_size(const MirKey& k) {
    switch (k.kind) {
        case MirKind::FillBytes:     return kFillBlock;
        case MirKind::FaRows:        return kFaRowsBlock;
        case MirKind::FaBwd:         return static_cast<std::uint32_t>(k.lanes);
        case MirKind::FilteredLrelu: return (k.op < 2u) ? 128u : 256u;
        case MirKind::GemmCm:
        case MirKind::ConvCm:        return kGemmCmTiles[k.op & 3u].wg;
        case MirKind::FaCm:
        case MirKind::FaBwdCm:       return static_cast<std::uint32_t>(k.lanes) * 32u;
        default:                     return kEwBlock;
    }
}

}  // namespace brotensor::kernels
