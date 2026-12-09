// Host quantizers to the GGUF block formats (ops/quant.h): Q8_0 (one FP16
// scale per 32 elements) and Q4_K (llama.cpp's quantize_row_q4_K_ref: per
// 32-element sub-block a weighted search for the scale and min that least-
// squares fit 4-bit codes, the sixteen of them packed to 6 bits under two
// FP16 super-block scales).

#include <brotensor/ops/quant.h>
#include <brotensor/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace brotensor {

namespace {

int nearest(float x) { return static_cast<int>(std::lrintf(x)); }

// The scale of the best fit x ~ scale * L + min over L in [0, nmax]; *neg_min
// receives -min (min clamped to <= 0). llama.cpp's make_qkx2_quants.
float fit_scale_min(int n, int nmax, const float* x, const float* w, uint8_t* L, uint8_t* Laux, float* neg_min) {
    const float rmin = -1.0f, rdelta = 0.1f;
    const int nstep = 20;
    float mn = x[0], mx = x[0], sum_w = w[0], sum_x = w[0] * x[0];
    for (int i = 1; i < n; ++i) {
        mn = std::min(mn, x[i]);
        mx = std::max(mx, x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if (mn > 0.0f) mn = 0.0f;
    if (mx == mn) {
        std::memset(L, 0, static_cast<std::size_t>(n));
        *neg_min = -mn;
        return 0.0f;
    }
    float iscale = nmax / (mx - mn);
    float scale = 1.0f / iscale;
    float best = 0.0f;
    for (int i = 0; i < n; ++i) {
        L[i] = static_cast<uint8_t>(std::clamp(nearest(iscale * (x[i] - mn)), 0, nmax));
        const float d = scale * L[i] + mn - x[i];
        best += w[i] * d * d;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (mx - mn);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int l = std::clamp(nearest(iscale * (x[i] - mn)), 0, nmax);
            Laux[i] = static_cast<uint8_t>(l);
            sum_l += w[i] * l;
            sum_l2 += w[i] * l * l;
            sum_xl += w[i] * l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0.0f) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
        float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0.0f) {
            this_min = 0.0f;
            this_scale = sum_xl / sum_l2;
        }
        float mad = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float d = this_scale * Laux[i] + this_min - x[i];
            mad += w[i] * d * d;
        }
        if (mad < best) {
            std::memcpy(L, Laux, static_cast<std::size_t>(n));
            best = mad;
            scale = this_scale;
            mn = this_min;
        }
    }
    *neg_min = -mn;
    return scale;
}

void scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void q4k_block(const float* x, uint8_t* out) {
    uint8_t L[256], Laux[32];
    float w[32], scales[8], mins[8];
    float sum_x2 = 0.0f;
    for (int l = 0; l < 256; ++l) sum_x2 += x[l] * x[l];
    const float av_x = std::sqrt(sum_x2 / 256.0f);
    float max_scale = 0.0f, max_min = 0.0f;
    for (int j = 0; j < 8; ++j) {
        for (int l = 0; l < 32; ++l) w[l] = av_x + std::fabs(x[32 * j + l]);
        scales[j] = fit_scale_min(32, 15, x + 32 * j, w, L + 32 * j, Laux, &mins[j]);
        max_scale = std::max(max_scale, scales[j]);
        max_min = std::max(max_min, mins[j]);
    }
    const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
    const float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
    uint8_t* sc = out + 4;
    std::memset(sc, 0, 12);
    for (int j = 0; j < 8; ++j) {
        const uint8_t ls = static_cast<uint8_t>(std::min(63, nearest(inv_scale * scales[j])));
        const uint8_t lm = static_cast<uint8_t>(std::min(63, nearest(inv_min * mins[j])));
        if (j < 4) {
            sc[j] = ls;
            sc[j + 4] = lm;
        } else {
            sc[j + 4] = static_cast<uint8_t>((ls & 0xF) | ((lm & 0xF) << 4));
            sc[j - 4] |= static_cast<uint8_t>((ls >> 4) << 6);
            sc[j] |= static_cast<uint8_t>((lm >> 4) << 6);
        }
    }
    const uint16_t dh = fp32_to_fp16_bits(max_scale / 63.0f);
    const uint16_t mh = fp32_to_fp16_bits(max_min / 63.0f);
    std::memcpy(out, &dh, 2);
    std::memcpy(out + 2, &mh, 2);
    const float d = fp16_bits_to_fp32(dh), dmin = fp16_bits_to_fp32(mh);
    for (int j = 0; j < 8; ++j) {
        uint8_t s, m;
        scale_min_k4(j, sc, &s, &m);
        const float ds = d * s;
        if (ds == 0.0f) {
            std::memset(L + 32 * j, 0, 32);
            continue;
        }
        const float dm = dmin * m;
        for (int i = 0; i < 32; ++i)
            L[32 * j + i] = static_cast<uint8_t>(std::clamp(nearest((x[32 * j + i] + dm) / ds), 0, 15));
    }
    uint8_t* qs = out + 16;
    for (int c = 0; c < 4; ++c)
        for (int l = 0; l < 32; ++l)
            qs[32 * c + l] = static_cast<uint8_t>(L[64 * c + l] | (L[64 * c + 32 + l] << 4));
}

}  // namespace

void quantize_q4k_host(const float* src, int rows, int cols, void* dst) {
    if (cols % 256 != 0) throw std::runtime_error("quantize_q4k_host: cols must be a multiple of 256");
    uint8_t* out = static_cast<uint8_t*>(dst);
    const long long blocks = static_cast<long long>(rows) * (cols / 256);
    for (long long b = 0; b < blocks; ++b) q4k_block(src + b * 256, out + b * 144);
}

void quantize_q8_0_host(const float* src, int rows, int cols, void* dst) {
    if (cols % 32 != 0) throw std::runtime_error("quantize_q8_0_host: cols must be a multiple of 32");
    uint8_t* out = static_cast<uint8_t*>(dst);
    const long long blocks = static_cast<long long>(rows) * (cols / 32);
    for (long long b = 0; b < blocks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = out + b * 34;
        const uint16_t dh = fp32_to_fp16_bits(d);
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(nearest(x[i] * id)));
    }
}

}  // namespace brotensor
