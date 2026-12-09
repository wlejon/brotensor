// Small ops on every GPU backend (MirKind::Misc, upfirdn2d on MirKind::Vision):
// the embedding lookup (a row gather), masked mean pooling and the slot /
// causal masks (brogameagent, LLM2Vec), threshold_u8 and rows_count_above
// (SAM's mask post-processing), xavier_init, the SGD / Adam steps and the MSE
// losses, attention_token_moments, and StyleGAN3's bias_act and upfirdn2d.
// Pooling, bias_act and upfirdn2d take FP32 / FP16 / BF16 (FP32 arithmetic);
// masks, optimiser state, losses and moments are FP32; threshold_u8 /
// rows_count_above read FP32 / FP16 / BF16. Masks are valid where >= 0.5.

#include "common.h"
#include "ops.h"
#include "../kernels/mir_misc.h"
#include "../kernels/mir_vision.h"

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

void ensure_ll(Tensor& t, long long r, long long c, Dtype dt, const char* op) {
    if (r < 0 || c < 0 || r * c > 0x7fffffffLL) fail(op, "output too large");
    ensure(t, static_cast<int>(r), static_cast<int>(c), dt);
}

std::int32_t i32(long long v) { return static_cast<std::int32_t>(v); }

void need_f32(const char* op, const Tensor& t, const char* name) {
    if (t.dtype != Dtype::FP32) fail(op, std::string(name) + " must be FP32");
}

// items threads, or one workgroup per item when per_group.
void misc(const char* op, Device dev, std::uint32_t code, Dtype dt, bool has_aux, std::uint64_t items, bool per_group,
          std::initializer_list<const void*> ptrs, std::initializer_list<std::int32_t> ints,
          std::initializer_list<float> flts = {}) {
    if (items == 0) return;
    const std::uint32_t gx = per_group ? static_cast<std::uint32_t>(std::min<std::uint64_t>(items, 65535))
                                       : kernels::groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kMiscBlock);
    launch_args(launch_1d(op, dev, MirKey{MirKind::Misc, code, dt, dt, 1, dt, static_cast<std::uint8_t>(has_aux)}, gx),
                ptrs, ints, flts);
}

// ─── embedding, pooling, masks ─────────────────────────────────────────────

// A row gather of the table by the device-resident INT32 indices (an index
// outside the table is clamped rather than faulting the device).
void embedding_lookup_forward(const Tensor& table, const int32_t* d_idx, int B, Tensor& out) {
    constexpr const char* op = "embedding_lookup_forward";
    require_fp(table.dtype, op);
    need(op, B >= 0, "B must be >= 0");
    ensure_ll(out, B, table.cols, table.dtype, op);
    if (B == 0 || table.cols == 0) return;
    need(op, d_idx != nullptr, "null index pointer");
    const Tensor idx = Tensor::view(table.device, const_cast<int32_t*>(d_idx), B, 1, Dtype::INT32);
    const detail::OpsVTable& v = detail::ops_for(table.device);
    if (!v.gather_rows) fail(op, "gather_rows is not implemented on this device");
    v.gather_rows(table, idx, out);
}

void masked_mean_pool_forward(const Tensor& X, const float* d_mask, Tensor& y) {
    constexpr const char* op = "masked_mean_pool_forward";
    require_fp(X.dtype, op);
    ensure_ll(y, X.cols, 1, X.dtype, op);
    if (X.cols == 0) return;
    misc(op, X.device, MI_MEAN_POOL, X.dtype, d_mask != nullptr, static_cast<std::uint64_t>(X.cols), false,
         {X.data, d_mask, y.data}, {i32(X.rows), i32(X.cols)});
}

void masked_mean_pool_backward(const Tensor& dY, const float* d_mask, int K, Tensor& dX) {
    constexpr const char* op = "masked_mean_pool_backward";
    require_fp(dY.dtype, op);
    need(op, K >= 0, "K must be >= 0");
    const long long D = dY.size();
    ensure_ll(dX, K, D, dY.dtype, op);
    misc(op, dY.device, MI_MEAN_POOL_BWD, dY.dtype, d_mask != nullptr, static_cast<std::uint64_t>(K) * D, false,
         {dY.data, d_mask, dX.data}, {i32(K), i32(D)});
}

void build_slot_mask(const Tensor& x, int offset, int K, int stride, Tensor& mask) {
    constexpr const char* op = "build_slot_mask";
    need_f32(op, x, "x");
    need(op, K >= 0 && offset >= 0 && stride >= 0, "offset, K and stride must be >= 0");
    need(op, K == 0 || offset + static_cast<long long>(K - 1) * stride < x.size(), "slots reach past x");
    ensure_ll(mask, K, 1, Dtype::FP32, op);
    misc(op, x.device, MI_SLOT_MASK, Dtype::FP32, false, static_cast<std::uint64_t>(K), false, {x.data, mask.data},
         {i32(K), i32(offset), i32(stride)});
}

void build_causal_mask_row(int L, int q, Tensor& mask) {
    constexpr const char* op = "build_causal_mask_row";
    ensure_ll(mask, std::max(L, 0), 1, Dtype::FP32, op);
    if (L <= 0) return;
    misc(op, mask.device, MI_CAUSAL_ROW, Dtype::FP32, false, static_cast<std::uint64_t>(L), false, {mask.data},
         {i32(L), i32(q)});
}

void threshold_u8(const Tensor& X, float t, Tensor& Y) {
    constexpr const char* op = "threshold_u8";
    require_fp(X.dtype, op);
    ensure(Y, X.rows, X.cols, Dtype::INT8);
    const std::uint32_t n = count32(X, op);
    misc(op, X.device, MI_THRESHOLD_U8, X.dtype, false, n, false, {X.data, Y.data}, {i32(n)}, {t});
}

void rows_count_above(const Tensor& X, float t_lo, float t_hi, Tensor& counts) {
    constexpr const char* op = "rows_count_above";
    require_fp(X.dtype, op);
    ensure(counts, X.rows, 2, Dtype::INT32);
    if (X.rows == 0) return;
    if (X.cols == 0) { counts.zero(); return; }
    misc(op, X.device, MI_COUNT_ABOVE, X.dtype, false, static_cast<std::uint64_t>(X.rows), true,
         {X.data, counts.data}, {i32(X.rows), i32(X.cols)}, {t_lo, t_hi});
}

// ─── init, optimisers, losses ──────────────────────────────────────────────

// Bit-identical to the CPU's sequential splitmix64 walk: element i draws at
// state + (i + 1) K, and the state advances by n K.
void xavier_init(Tensor& W, uint64_t& rng_state) {
    constexpr const char* op = "xavier_init";
    need_f32(op, W, "W");
    const std::uint32_t n = count32(W, op);
    if (n == 0) return;
    const float limit = std::sqrt(6.0f / static_cast<float>(W.rows + W.cols));
    misc(op, W.device, MI_XAVIER, Dtype::FP32, false, n, false, {W.data},
         {i32(n), static_cast<std::int32_t>(static_cast<std::uint32_t>(rng_state)),
          static_cast<std::int32_t>(static_cast<std::uint32_t>(rng_state >> 32))},
         {limit});
    rng_state += static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ULL;
}

void sgd_step(Tensor& param, Tensor& grad, Tensor& velocity, float lr, float momentum) {
    constexpr const char* op = "sgd_step";
    for (const Tensor* t : {&param, &grad, &velocity}) need_f32(op, *t, "param, grad and velocity");
    need(op, grad.size() == param.size() && velocity.size() == param.size(), "size mismatch");
    const std::uint32_t n = count32(param, op);
    misc(op, param.device, MI_SGD, Dtype::FP32, false, n, false, {param.data, grad.data, velocity.data}, {i32(n)},
         {lr, momentum});
}

void adam_step(Tensor& param, const Tensor& grad, Tensor& m, Tensor& v, float lr, float beta1, float beta2, float eps,
               int step) {
    constexpr const char* op = "adam_step";
    for (const Tensor* t : std::initializer_list<const Tensor*>{&param, &grad, &m, &v}) {
        need_f32(op, *t, "param, grad, m and v");
    }
    need(op, grad.size() == param.size() && m.size() == param.size() && v.size() == param.size(), "size mismatch");
    const float ibc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step)));
    const float ibc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step)));
    const std::uint32_t n = count32(param, op);
    misc(op, param.device, MI_ADAM, Dtype::FP32, false, n, false, {param.data, grad.data, m.data, v.data}, {i32(n)},
         {ibc1, ibc2, lr, beta1, beta2, eps});
}

float mse_vec_forward(const Tensor& pred, const Tensor& target) {
    constexpr const char* op = "mse_vec_forward";
    need_f32(op, pred, "pred");
    need_f32(op, target, "target");
    need(op, target.size() == pred.size(), "size mismatch");
    const std::uint32_t n = count32(pred, op);
    if (n == 0) return 0.0f;
    Tensor out = Tensor::empty_on(pred.device, 1, 1, Dtype::FP32);
    launch_args(launch_1d(op, pred.device, MirKey{MirKind::Misc, MI_MSE_SUM}, 1), {pred.data, target.data, out.data},
                {i32(n)});
    float s = 0.0f;
    out.copy_to_host_raw(&s, sizeof(float));
    return s / static_cast<float>(n);
}

void mse_vec_backward(const Tensor& pred, const Tensor& target, Tensor& dPred) {
    constexpr const char* op = "mse_vec_backward";
    need_f32(op, pred, "pred");
    need_f32(op, target, "target");
    need(op, target.size() == pred.size(), "size mismatch");
    ensure(dPred, pred.rows, pred.cols, Dtype::FP32);
    const std::uint32_t n = count32(pred, op);
    misc(op, pred.device, MI_MSE_BWD, Dtype::FP32, false, n, false, {pred.data, target.data, dPred.data}, {i32(n)},
         {n ? 2.0f / static_cast<float>(n) : 0.0f});
}

void mse_vec_per_sample(const Tensor& pred, const Tensor& target, Tensor& dPred, Tensor& loss_per_sample) {
    constexpr const char* op = "mse_vec_per_sample";
    need_f32(op, pred, "pred");
    need_f32(op, target, "target");
    need(op, target.size() == pred.size(), "size mismatch");
    ensure(dPred, pred.rows, pred.cols, Dtype::FP32);
    ensure_ll(loss_per_sample, pred.size(), 1, Dtype::FP32, op);
    const std::uint32_t n = count32(pred, op);
    misc(op, pred.device, MI_MSE_SAMPLE, Dtype::FP32, false, n, false,
         {pred.data, target.data, dPred.data, loss_per_sample.data}, {i32(n)});
}

// ─── cross-attention moments ───────────────────────────────────────────────

void attention_token_moments(const Tensor& Attn, int h_lat, int w_lat, Tensor& mass, Tensor& centroid) {
    constexpr const char* op = "attention_token_moments";
    require_fp(Attn.dtype, op);
    need(op, h_lat > 0 && w_lat > 0, "h_lat and w_lat must be positive");
    need(op, Attn.rows == h_lat * w_lat, "Attn.rows must equal h_lat * w_lat");
    const int Lk = Attn.cols;
    ensure(mass, Lk, 1, Dtype::FP32);
    ensure(centroid, Lk, 2, Dtype::FP32);
    misc(op, Attn.device, MI_MOMENTS, Attn.dtype, false, static_cast<std::uint64_t>(Lk), true,
         {Attn.data, mass.data, centroid.data}, {i32(Attn.rows), i32(Lk), i32(w_lat)});
}

// ─── StyleGAN3 bias_act / upfirdn2d ────────────────────────────────────────

void check_bias_act(const char* op, const Tensor& X, const Tensor* b, int N, int C, int HW, int act) {
    require_fp(X.dtype, op);
    need(op, act == 0 || act == 1, "act must be 0 (linear) or 1 (lrelu)");
    need(op, N >= 0 && C >= 0 && HW >= 0, "negative dimension");
    need(op, X.rows == N && X.cols == static_cast<long long>(C) * HW, "X shape mismatch");
    if (b && b->data) {
        need(op, b->dtype == X.dtype, "b.dtype must match X.dtype");
        need(op, b->size() == C, "b must have C elements");
    }
}

void bias_act_forward(const Tensor& X, const Tensor* b, int N, int C, int HW, int act, float alpha, float gain,
                      float clamp, Tensor& Y) {
    constexpr const char* op = "bias_act_forward";
    check_bias_act(op, X, b, N, C, HW, act);
    ensure_ll(Y, N, static_cast<long long>(C) * HW, X.dtype, op);
    const std::uint32_t n = count32(X, op);
    const void* bp = b ? b->data : nullptr;
    misc(op, X.device, MI_BIAS_ACT, X.dtype, bp != nullptr, n, false, {X.data, bp, Y.data},
         {i32(n), i32(C), i32(std::max(HW, 1)), i32(act)}, {alpha, gain, clamp});
}

void bias_act_backward(const Tensor& dY, const Tensor& X, const Tensor* b, int N, int C, int HW, int act, float alpha,
                       float gain, float clamp, Tensor& dX, Tensor* dB) {
    constexpr const char* op = "bias_act_backward";
    check_bias_act(op, X, b, N, C, HW, act);
    need(op, dY.dtype == X.dtype, "dY.dtype must match X.dtype");
    need(op, dY.rows == N && dY.cols == X.cols, "dY shape mismatch");
    if (dB) {
        need(op, dB->dtype == X.dtype, "dB.dtype must match X.dtype");
        need(op, dB->size() == C, "dB must have C elements");
    }
    ensure(dX, N, X.cols, X.dtype);
    if (N == 0 || X.cols == 0) return;
    const std::uint32_t n = count32(X, op);
    const void* bp = b ? b->data : nullptr;
    misc(op, X.device, MI_BIAS_ACT_BWD, X.dtype, bp != nullptr, n, false, {dY.data, X.data, bp, dX.data},
         {i32(n), i32(C), i32(HW), i32(act)}, {alpha, gain, clamp});
    if (dB && dB->data) {  // dB[c] += sum over (n, k) of the gradient
        misc(op, X.device, MI_BIAS_ACT_DB, X.dtype, bp != nullptr, static_cast<std::uint64_t>(C), true,
             {dY.data, X.data, bp, dB->data}, {i32(N), i32(C), i32(HW), i32(act)}, {alpha, gain, clamp});
    }
}

void upfirdn2d_run(const char* op, const Tensor& In, int N, int C, int Hin, int Win, const Tensor& f, int fH, int fW,
                   int up_x, int up_y, int down_x, int down_y, int px0, int px1, int py0, int py1, bool flip,
                   float gain, Tensor& Out) {
    require_fp(In.dtype, op);
    need(op, f.dtype == In.dtype, "f.dtype must match input.dtype");
    need(op, up_x >= 1 && up_y >= 1 && down_x >= 1 && down_y >= 1, "up/down factors must be >= 1");
    need(op, N >= 0 && C >= 0 && Hin >= 0 && Win >= 0, "negative dimension");
    need(op, In.rows == N && In.cols == static_cast<long long>(C) * Hin * Win, "input shape mismatch");
    need(op, f.rows == fH && f.cols == fW && fH > 0 && fW > 0, "filter shape mismatch");
    const int Hp = Hin * up_y + py0 + py1, Wp = Win * up_x + px0 + px1;
    need(op, Hp >= fH && Wp >= fW, "padded input smaller than filter");
    const int Hout = (Hp - fH) / down_y + 1, Wout = (Wp - fW) / down_x + 1;
    ensure_ll(Out, N, static_cast<long long>(C) * Hout * Wout, In.dtype, op);
    const std::uint64_t items = static_cast<std::uint64_t>(N) * C * Hout * Wout;
    if (items == 0) return;
    launch_args(launch_1d(op, In.device,
                          MirKey{MirKind::Vision, MI_UPFIRDN, In.dtype, In.dtype, 1, In.dtype,
                                 static_cast<std::uint8_t>(flip ? 1u : 0u)},
                          kernels::groups_1d(static_cast<std::uint32_t>(items), 1, kernels::kVisionBlock)),
                {In.data, f.data, Out.data},
                {i32(static_cast<long long>(N) * C), i32(Hin), i32(Win), i32(Hout), i32(Wout), i32(fH), i32(fW),
                 i32(up_x), i32(up_y), i32(down_x), i32(down_y), i32(px0), i32(py0)},
                {gain});
}

void upfirdn2d_forward(const Tensor& X, const Tensor& f, int N, int C, int H, int Wd, int fH, int fW, int up_x,
                       int up_y, int down_x, int down_y, int pad_x0, int pad_x1, int pad_y0, int pad_y1,
                       bool flip_filter, float gain, Tensor& Y) {
    upfirdn2d_run("upfirdn2d_forward", X, N, C, H, Wd, f, fH, fW, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0,
                  pad_y1, flip_filter, gain, Y);
}

// The adjoint is the forward with up / down swapped, the flip inverted and
// the padding recomputed (NVlabs _upfirdn2d_cuda, as the CPU does).
void upfirdn2d_backward(const Tensor& dY, const Tensor& f, int N, int C, int H, int Wd, int fH, int fW, int up_x,
                        int up_y, int down_x, int down_y, int pad_x0, int pad_x1, int pad_y0, int pad_y1,
                        bool flip_filter, float gain, Tensor& dX) {
    constexpr const char* op = "upfirdn2d_backward";
    need(op, down_x >= 1 && down_y >= 1, "up/down factors must be >= 1");
    const int Hout = (H * up_y + pad_y0 + pad_y1 - fH) / down_y + 1;
    const int Wout = (Wd * up_x + pad_x0 + pad_x1 - fW) / down_x + 1;
    const int p_x0 = fW - pad_x0 - 1, p_x1 = Wd * up_x - Wout * down_x + pad_x0 - up_x + 1;
    const int p_y0 = fH - pad_y0 - 1, p_y1 = H * up_y - Hout * down_y + pad_y0 - up_y + 1;
    upfirdn2d_run(op, dY, N, C, Hout, Wout, f, fH, fW, down_x, down_y, up_x, up_y, p_x0, p_x1, p_y0, p_y1,
                  !flip_filter, gain, dX);
    need(op, dX.rows == N && dX.cols == static_cast<long long>(C) * H * Wd, "internal dX shape mismatch");
}

}  // namespace

void fill_vtable_misc(detail::OpsVTable& v) {
    fill(v.embedding_lookup_forward, &embedding_lookup_forward);
    fill(v.masked_mean_pool_forward, &masked_mean_pool_forward);
    fill(v.masked_mean_pool_backward, &masked_mean_pool_backward);
    fill(v.build_slot_mask, &build_slot_mask);
    fill(v.build_causal_mask_row, &build_causal_mask_row);
    fill(v.threshold_u8, &threshold_u8);
    fill(v.rows_count_above, &rows_count_above);
    fill(v.xavier_init, &xavier_init);
    fill(v.sgd_step, &sgd_step);
    fill(v.adam_step, &adam_step);
    fill(v.mse_vec_forward, &mse_vec_forward);
    fill(v.mse_vec_backward, &mse_vec_backward);
    fill(v.mse_vec_per_sample, &mse_vec_per_sample);
    fill(v.attention_token_moments, &attention_token_moments);
    fill(v.bias_act_forward, &bias_act_forward);
    fill(v.bias_act_backward, &bias_act_backward);
    fill(v.upfirdn2d_forward, &upfirdn2d_forward);
    fill(v.upfirdn2d_backward, &upfirdn2d_backward);
}

}  // namespace brotensor::gpu
