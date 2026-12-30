// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated DeltaNet recurrent update. NOT YET RUN ON A CARD.
//
// Target mapping: one value head per compute core (48 heads). The fp32 state
// S[128, 128] stays in that core's L1 across tokens, at a fixed address, so a
// captured trace can reuse it. S is indexed [key, value].
//
// Per token, per head:
//   S     = S * decay
//   mem   = S^T k                  (sum over the key axis)
//   delta = (v - mem) * beta
//   S     = S + k outer delta
//   o     = S^T q
//
// L1 inputs: k[128], v[128], q[128], beta, decay. Output: o[128].
// fp32 accumulation is required because the reference keeps S in fp32.
//
// Status: design sketch. The body below is intentionally not a finished
// compute kernel; it records the buffer contract for the 7 AM implementation.
// The scalar golden model is qwen38::deltanet_step in qwen38_ref_ops.hpp.

void kernel_main() {
    constexpr unsigned kState = 0;
    constexpr unsigned kK = 1;
    constexpr unsigned kV = 2;
    constexpr unsigned kQ = 3;
    constexpr unsigned kGates = 4;
    constexpr unsigned kOut = 5;
    (void)kState; (void)kK; (void)kV; (void)kQ; (void)kGates; (void)kOut;
}
