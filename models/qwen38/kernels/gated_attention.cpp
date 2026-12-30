// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B gated-attention pieces missing from the Llama decode path.
// NOT YET RUN ON A CARD.
//
// Geometry: 24 query heads, 4 KV heads, head dim 256, partial RoPE on 64 dims,
// theta 1e7. q_proj emits [q(256) | gate(256)] per head, 12288 values total.
//
// Reused from decode_llama_card.py / decode_fused.py:
//   q/k RMSNorm via decode_norm.cpp / FlatNorm, gamma = 1 + weight, width 256
//   KV append via ttnn.experimental.paged_fused_update_cache
//   attention via ttnn.transformer.scaled_dot_product_attention_decode, scale 1/16
//   o_proj, SwiGLU MLP, final norm, argmax
//
// New:
//   1. split each head into q and gate
//   2. RoPE only on dims [0, 64), rotate_half pairs (i, i+32); dims 64..255 unchanged
//   3. attention output *= sigmoid(gate) before o_proj
//
// Golden model: qwen38::partial_rope and qwen38::attn_output_gate.

void kernel_main() {}
