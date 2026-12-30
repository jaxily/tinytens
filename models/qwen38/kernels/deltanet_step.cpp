// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated DeltaNet recurrent update. BRISC scalar kernel.
// NOT RUN ON A CARD.
//
// One value head per core is the intended mapping (48 heads). The fp32 state
// S[128, 128] stays at a fixed L1 address across tokens. S is [key, value].
//
// Common runtime args (fp32 L1 addresses):
//   0 S      [heads_on_core, 128, 128]
//   1 q, 2 k, 3 v   [heads_on_core, 128]
//   4 beta, 5 decay [heads_on_core]
//   6 o      [heads_on_core, 128]
// Per-core runtime args:
//   0 number of heads owned by this core
//
//   S = S * decay
//   delta = (v - S^T k) * beta
//   S = S + k outer delta
//   o = S^T q

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    volatile tt_l1_ptr float* S = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
    const volatile tt_l1_ptr float* q = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
    const volatile tt_l1_ptr float* k = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(2));
    const volatile tt_l1_ptr float* v = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(3));
    const volatile tt_l1_ptr float* beta = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(4));
    const volatile tt_l1_ptr float* decay = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(5));
    volatile tt_l1_ptr float* o = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(6));
    const uint32_t heads = get_arg_val<uint32_t>(0);

    constexpr uint32_t D = 128;
    float delta[D];

    for (uint32_t h = 0; h < heads; h++) {
        volatile tt_l1_ptr float* Sh = S + h * D * D;
        const volatile tt_l1_ptr float* qh = q + h * D;
        const volatile tt_l1_ptr float* kh = k + h * D;
        const volatile tt_l1_ptr float* vh = v + h * D;
        volatile tt_l1_ptr float* oh = o + h * D;
        const float dec = decay[h];
        const float bt = beta[h];

        for (uint32_t i = 0; i < D * D; i++) Sh[i] = Sh[i] * dec;

        for (uint32_t j = 0; j < D; j++) {
            float mem = 0.f;
            for (uint32_t i = 0; i < D; i++) mem += Sh[i * D + j] * kh[i];
            delta[j] = (vh[j] - mem) * bt;
        }
        for (uint32_t i = 0; i < D; i++) {
            const float ki = kh[i];
            for (uint32_t j = 0; j < D; j++) Sh[i * D + j] = Sh[i * D + j] + ki * delta[j];
        }
        for (uint32_t j = 0; j < D; j++) {
            float acc = 0.f;
            for (uint32_t i = 0; i < D; i++) acc += Sh[i * D + j] * qh[i];
            oh[j] = acc;
        }
    }
}
