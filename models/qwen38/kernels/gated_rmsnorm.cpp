// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet gated RMSNorm. BRISC scalar kernel. NOT RUN ON A CARD.
//
// Common runtime args (fp32 L1):
//   0 o [48,128]   1 w [128]   2 z [48,128]   3 out [48,128]
// Per head: out = w * o / sqrt(mean(o^2) + 1e-6) * silu(z)
// The weight is plain w, not 1 + w.

#include "api/dataflow/dataflow_api.h"

static inline float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

void kernel_main() {
    const volatile tt_l1_ptr float* o = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
    const volatile tt_l1_ptr float* w = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
    const volatile tt_l1_ptr float* z = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(2));
    volatile tt_l1_ptr float* out = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(3));

    constexpr uint32_t kHeads = 48;
    constexpr uint32_t D = 128;
    for (uint32_t h = 0; h < kHeads; h++) {
        const volatile tt_l1_ptr float* oh = o + h * D;
        float s = 0.f;
        for (uint32_t i = 0; i < D; i++) s += oh[i] * oh[i];
        float inv = 1.0f / __builtin_sqrtf(s / static_cast<float>(D) + 1e-6f);
        for (uint32_t i = 0; i < D; i++) {
            out[h * D + i] = w[i] * oh[i] * inv * silu(z[h * D + i]);
        }
    }
}
