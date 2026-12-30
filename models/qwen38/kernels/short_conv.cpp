// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B depthwise causal conv1d (kernel 4) + SiLU. BRISC scalar kernel.
// NOT RUN ON A CARD.
//
// Common runtime args (L1 byte addresses of fp32 buffers on this core):
//   0 x        [channels] current projected qkv slice
//   1 weight   [channels, 4]
//   2 hist     [channels, 3] previous inputs, oldest first; updated in place
//   3 out      [channels]
// Per-core runtime args:
//   0 channel count owned by this core
//
// out[c] = silu(h0*w0 + h1*w1 + h2*w2 + x*w3); then h0=h1, h1=h2, h2=x.
// Suggested split: 160 channels on each of 64 cores (10240 channels).

#include "api/dataflow/dataflow_api.h"

static inline float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t channels = get_arg_val<uint32_t>(0);

    const volatile tt_l1_ptr float* x = reinterpret_cast<const volatile tt_l1_ptr float*>(x_addr);
    const volatile tt_l1_ptr float* w = reinterpret_cast<const volatile tt_l1_ptr float*>(w_addr);
    volatile tt_l1_ptr float* h = reinterpret_cast<volatile tt_l1_ptr float*>(h_addr);
    volatile tt_l1_ptr float* o = reinterpret_cast<volatile tt_l1_ptr float*>(o_addr);

    for (uint32_t c = 0; c < channels; c++) {
        volatile tt_l1_ptr float* hc = h + c * 3;
        const volatile tt_l1_ptr float* wc = w + c * 4;
        float acc = hc[0] * wc[0] + hc[1] * wc[1] + hc[2] * wc[2] + x[c] * wc[3];
        o[c] = silu(acc);
        hc[0] = hc[1];
        hc[1] = hc[2];
        hc[2] = x[c];
    }
}
