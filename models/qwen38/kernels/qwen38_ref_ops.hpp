// SPDX-License-Identifier: Apache-2.0
// Host-side scalar definitions of the new Qwen3.8-27B decode ops.
// These mirror models/qwen38/reference.py and are the golden model for the
// device kernels in this directory. Plain C++, compiles without a card.
#pragma once
#include <cmath>

namespace qwen38 {

constexpr int kConvDim = 10240;   // 2 * 16 * 128 + 48 * 128
constexpr int kQkHeads = 16;
constexpr int kVHeads = 48;
constexpr int kHeadDim = 128;

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// Depthwise causal conv, kernel 4, followed by SiLU.
// hist holds the previous 3 inputs per channel, oldest first: [kConvDim, 3]. Updated in place.
inline void conv_step(const float* qkv, const float* weight /*[kConvDim, 4]*/, float* hist, float* out) {
    for (int c = 0; c < kConvDim; ++c) {
        float* h = hist + c * 3;
        const float* w = weight + c * 4;
        float acc = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + qkv[c] * w[3];
        out[c] = silu(acc);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = qkv[c];
    }
}

// beta = sigmoid(b); decay = exp(-exp(A_log) * softplus(a + dt_bias)).
inline void gates(const float* a, const float* b, const float* A_log, const float* dt_bias,
                  float* beta, float* decay) {
    for (int h = 0; h < kVHeads; ++h) {
        beta[h] = sigmoid(b[h]);
        float g = -std::exp(A_log[h]) * softplus(a[h] + dt_bias[h]);
        decay[h] = std::exp(g);
    }
}

// L2-normalise each of 16 Q/K heads and map value head h to Q/K head h / 3.
// q is also scaled by 1/sqrt(128).
inline void qk_norm_expand(const float* conv, float* q48, float* k48, float* v48) {
    const int kd = kQkHeads * kHeadDim;
    auto norm = [](const float* src, float* dst, float extra) {
        float s = 0.f;
        for (int i = 0; i < kHeadDim; ++i) s += src[i] * src[i];
        float inv = 1.0f / std::sqrt(s + 1e-6f) * extra;
        for (int i = 0; i < kHeadDim; ++i) dst[i] = src[i] * inv;
    };
    for (int h = 0; h < kVHeads; ++h) {
        int src = h / 3;
        norm(conv + src * kHeadDim, q48 + h * kHeadDim, 1.0f / std::sqrt(float(kHeadDim)));
        norm(conv + kd + src * kHeadDim, k48 + h * kHeadDim, 1.0f);
        const float* v = conv + 2 * kd + h * kHeadDim;
        for (int i = 0; i < kHeadDim; ++i) v48[h * kHeadDim + i] = v[i];
    }
}

// One recurrent gated-delta step for all 48 heads.
// S is [48, 128, 128], index (h, key, value). Updated in place.
inline void deltanet_step(float* S, const float* q, const float* k, const float* v,
                          const float* beta, const float* decay, float* o) {
    for (int h = 0; h < kVHeads; ++h) {
        float* Sh = S + h * kHeadDim * kHeadDim;
        const float* qh = q + h * kHeadDim;
        const float* kh = k + h * kHeadDim;
        const float* vh = v + h * kHeadDim;
        float* oh = o + h * kHeadDim;
        for (int i = 0; i < kHeadDim * kHeadDim; ++i) Sh[i] *= decay[h];
        float delta[kHeadDim];
        for (int j = 0; j < kHeadDim; ++j) {
            float mem = 0.f;
            for (int i = 0; i < kHeadDim; ++i) mem += Sh[i * kHeadDim + j] * kh[i];
            delta[j] = (vh[j] - mem) * beta[h];
        }
        for (int i = 0; i < kHeadDim; ++i)
            for (int j = 0; j < kHeadDim; ++j) Sh[i * kHeadDim + j] += kh[i] * delta[j];
        for (int j = 0; j < kHeadDim; ++j) {
            float acc = 0.f;
            for (int i = 0; i < kHeadDim; ++i) acc += Sh[i * kHeadDim + j] * qh[i];
            oh[j] = acc;
        }
    }
}

// Per V head: w * o / sqrt(mean(o^2) + eps) * silu(z). Plain w, not 1 + w.
inline void gated_rmsnorm(const float* o, const float* w, const float* z, float* out, float eps = 1e-6f) {
    for (int h = 0; h < kVHeads; ++h) {
        const float* oh = o + h * kHeadDim;
        float s = 0.f;
        for (int i = 0; i < kHeadDim; ++i) s += oh[i] * oh[i];
        float inv = 1.0f / std::sqrt(s / kHeadDim + eps);
        for (int i = 0; i < kHeadDim; ++i)
            out[h * kHeadDim + i] = w[i] * oh[i] * inv * silu(z[h * kHeadDim + i]);
    }
}

// Gated attention output gate: o *= sigmoid(gate), 24 heads x 256.
inline void attn_output_gate(float* o, const float* gate, int n = 24 * 256) {
    for (int i = 0; i < n; ++i) o[i] *= sigmoid(gate[i]);
}

// Partial RoPE on the first 64 of 256 dims, rotate_half pairing (i, i+32).
inline void partial_rope(float* x, const float* cos, const float* sin) {
    float in[64];
    for (int i = 0; i < 64; ++i) in[i] = x[i];
    for (int i = 0; i < 64; ++i) {
        float rot = i < 32 ? -in[i + 32] : in[i - 32];
        x[i] = in[i] * cos[i] + rot * sin[i];
    }
}

}  // namespace qwen38
