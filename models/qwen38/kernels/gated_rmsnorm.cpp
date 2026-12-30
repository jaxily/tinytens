// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet gated RMSNorm. NOT YET RUN ON A CARD.
// Per 128-wide V head:
//   out = norm_weight * o / sqrt(mean(o^2) + 1e-6) * silu(z)
// The weight is used directly, not as (1 + weight).
// Golden model: qwen38::gated_rmsnorm.

void kernel_main() {}
