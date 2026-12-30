// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B gated-attention pieces that the Llama decode path does not have.
// BRISC scalar kernel. NOT RUN ON A CARD.
//
// Geometry: 24 query heads, 4 KV heads, head dim 256, partial RoPE on 64 dims.
// q_proj output is [24, 512] = per head [q(256) | gate(256)].
//
// Reused unchanged from decode_llama_card.py / decode_fused.py:
//   projections: stack_matmul_compressed.cpp / decode_matmul.cpp
//   q/k RMSNorm: decode_norm.cpp, gamma = 1 + weight, width 256
//   KV append and scaled_dot_product_attention_decode (scale 1/16)
//   o_proj, SwiGLU, final norm, decode_argmax.cpp
//
// This kernel, selected by per-core arg 0:
//   mode 0: split q_proj [24,512] into q [24,256] and gate [24,256]
//   mode 1: partial RoPE on q [24,256] and k [4,256], first 64 dims,
//           rotate_half pairs (i, i+32); dims 64..255 unchanged
//   mode 2: attention output [24,256] *= sigmoid(gate)
//
// Common runtime args:
//   mode 0: 0 qg [24,512], 1 q [24,256], 2 gate [24,256]
//   mode 1: 0 q [24,256], 1 k [4,256], 2 cos [64], 3 sin [64]
//   mode 2: 0 attn_out [24,256], 1 gate [24,256]

#include "api/dataflow/dataflow_api.h"

static inline float sigmoid(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }

static inline void rope_head(volatile tt_l1_ptr float* x,
                             const volatile tt_l1_ptr float* cs,
                             const volatile tt_l1_ptr float* sn) {
    float in[64];
    for (uint32_t i = 0; i < 64; i++) in[i] = x[i];
    for (uint32_t i = 0; i < 64; i++) {
        float rot = i < 32 ? -in[i + 32] : in[i - 32];
        x[i] = in[i] * cs[i] + rot * sn[i];
    }
}

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    if (mode == 0) {
        const volatile tt_l1_ptr float* qg = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
        volatile tt_l1_ptr float* q = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
        volatile tt_l1_ptr float* gate = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(2));
        for (uint32_t h = 0; h < 24; h++) {
            for (uint32_t i = 0; i < 256; i++) {
                q[h * 256 + i] = qg[h * 512 + i];
                gate[h * 256 + i] = qg[h * 512 + 256 + i];
            }
        }
    } else if (mode == 1) {
        volatile tt_l1_ptr float* q = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
        volatile tt_l1_ptr float* k = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
        const volatile tt_l1_ptr float* cs = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(2));
        const volatile tt_l1_ptr float* sn = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(3));
        for (uint32_t h = 0; h < 24; h++) rope_head(q + h * 256, cs, sn);
        for (uint32_t h = 0; h < 4; h++) rope_head(k + h * 256, cs, sn);
    } else {
        volatile tt_l1_ptr float* o = reinterpret_cast<volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(0));
        const volatile tt_l1_ptr float* gate = reinterpret_cast<const volatile tt_l1_ptr float*>(get_common_arg_val<uint32_t>(1));
        for (uint32_t i = 0; i < 24 * 256; i++) o[i] = o[i] * sigmoid(gate[i]);
    }
}
