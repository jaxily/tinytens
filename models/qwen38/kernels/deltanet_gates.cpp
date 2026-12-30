// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet gates and Q/K preparation. BRISC scalar kernel.
// NOT RUN ON A CARD.
//
// Common runtime args (fp32 L1 addresses):
//   0 a, 1 b, 2 A_log, 3 dt_bias     [48]
//   4 beta, 5 decay                  [48] outputs
//   6 conv                           [10240] = q[16,128] | k[16,128] | v[48,128]
//   7 q48, 8 k48, 9 v48              [48,128] outputs
//
// beta = sigmoid(b)
// decay = exp(-exp(A_log) * softplus(a + dt_bias))
// q, k: L2 norm over 128; q scaled by 1/sqrt(128)
// value head h reads Q/K head h/3

#include "api/dataflow/dataflow_api.h"

static inline float sigmoid(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : __builtin_log1pf(__builtin_expf(x)); }

void kernel_main() {
    const volatile tt_l1_ptr float* a = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
    const volatile tt_l1_ptr float* b = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
    const volatile tt_l1_ptr float* A_log = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(2));
    const volatile tt_l1_ptr float* dt = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(3));
    volatile tt_l1_ptr float* beta = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(4));
    volatile tt_l1_ptr float* decay = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(5));
    const volatile tt_l1_ptr float* conv = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(6));
    volatile tt_l1_ptr float* q48 = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(7));
    volatile tt_l1_ptr float* k48 = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(8));
    volatile tt_l1_ptr float* v48 = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(9));

    constexpr uint32_t kHeads = 48;
    constexpr uint32_t kDim = 128;
    constexpr uint32_t kQk = 16 * 128;

    for (uint32_t h = 0; h < kHeads; h++) {
        beta[h] = sigmoid(b[h]);
        float g = -__builtin_expf(A_log[h]) * softplus(a[h] + dt[h]);
        decay[h] = __builtin_expf(g);
    }

    const float qscale = 1.0f / __builtin_sqrtf(static_cast<float>(kDim));
    for (uint32_t h = 0; h < kHeads; h++) {
        const uint32_t src = h / 3;
        const volatile tt_l1_ptr float* qs = conv + src * kDim;
        const volatile tt_l1_ptr float* ks = conv + kQk + src * kDim;
        float sq = 0.f, sk = 0.f;
        for (uint32_t i = 0; i < kDim; i++) {
            sq += qs[i] * qs[i];
            sk += ks[i] * ks[i];
        }
        float iq = 1.0f / __builtin_sqrtf(sq + 1e-6f) * qscale;
        float ik = 1.0f / __builtin_sqrtf(sk + 1e-6f);
        for (uint32_t i = 0; i < kDim; i++) {
            q48[h * kDim + i] = qs[i] * iq;
            k48[h * kDim + i] = ks[i] * ik;
            v48[h * kDim + i] = conv[2 * kQk + h * kDim + i];
        }
    }
}
