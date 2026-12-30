// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet gates and Q/K preparation. NOT YET RUN ON A CARD.
//
//   beta  = sigmoid(b)
//   decay = exp(-exp(A_log) * softplus(a + dt_bias))
//   q and k: L2 norm over 128; q is then scaled by 1/sqrt(128)
//   value head h reads Q/K head h / 3 (repeat_interleave)
//
// Golden model: qwen38::gates and qwen38::qk_norm_expand.

void kernel_main() {}
