#pragma once

// Single-source MIR builders for the hyper-connection and mixture-of-experts
// row kernels (ops/moe.h): MOE_* in op_codes.h.

#include "mir_common.h"

namespace brotensor::kernels {

inline constexpr std::uint32_t kMoeBlock = 256;
// attention_indexed's workgroup: the query heads sharing a kv head, at most
// kQsaMaxGroup of them and kQsaMaxGroupDim outputs (kQsaOutsPerThread a
// thread); the listed rows staged kQsaTileFloats / head_dim at a time (at
// most kQsaMaxTileKeys), their kQsaMaxScores scores beside them.
inline constexpr std::uint32_t kQsaOutsPerThread = 8;
inline constexpr std::uint32_t kQsaMaxGroupDim = kQsaOutsPerThread * kMoeBlock;
inline constexpr std::uint32_t kQsaTileFloats = 3200;
inline constexpr std::uint32_t kQsaMaxScores = 2048;
inline constexpr std::uint32_t kQsaMaxTileKeys = 256;
inline constexpr std::uint32_t kQsaMaxGroup = 64;

// dt0 / dt1 / dt2: the storage dtypes each op documents in mir_moe.cpp.
brass::Function* build_moe_mir(brass::Module& mod, std::uint32_t op, Dtype dt0, Dtype dt1, Dtype dt2);

// The sparse-attention bodies (mir_qsa.cpp), built into build_moe_mir's function.
void build_qsa_select(Ctx& c, const std::vector<Value*>& p);
void build_attn_indexed(Ctx& c, const std::vector<Value*>& p, Dtype dt, bool vec8 = false);
// The device quantizers (mir_quantize.cpp).
void build_quant_q4k(Ctx& c, const std::vector<Value*>& p, Dtype dt);
void build_quant_q8_0(Ctx& c, const std::vector<Value*>& p, Dtype dt);
// The grouped expert linear's plan and unsort (mir_moe_plan.cpp); the plan
// takes at most kMoePlanMaxExperts experts.
inline constexpr std::uint32_t kMoePlanMaxExperts = 1024;
void build_moe_plan_count(Ctx& c, const std::vector<Value*>& p, Dtype dt);
void build_moe_plan_scan(Ctx& c, const std::vector<Value*>& p, Dtype dt);
void build_moe_plan_place(Ctx& c, const std::vector<Value*>& p, Dtype dt);
void build_moe_unsort(Ctx& c, const std::vector<Value*>& p, Dtype dt);

}  // namespace brotensor::kernels
