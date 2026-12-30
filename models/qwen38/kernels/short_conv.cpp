// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B depthwise causal conv1d, kernel 4, plus SiLU. NOT YET RUN ON A CARD.
//
// 10240 channels. History is the previous 3 projected qkv inputs, oldest first,
// stored in L1 at a fixed address.
//   out[c] = silu(h0*w0 + h1*w1 + h2*w2 + x*w3)
//   shift: h0 = h1, h1 = h2, h2 = x
// Suggested split: 160 channels per core across 64 cores.
// Golden model: qwen38::conv_step.

void kernel_main() {}
