// SPDX-License-Identifier: Apache-2.0
// Compile-and-run check of the scalar golden ops. No device access.
// Build: g++ -O2 -std=c++17 host_ref_check.cpp -o /tmp/qwen38_ref_check
#include "qwen38_ref_ops.hpp"
#include <cstdio>
#include <vector>

int main() {
    using namespace qwen38;
    std::vector<float> hist(kConvDim * 3, 0.f), w(kConvDim * 4, 0.25f), x(kConvDim, 1.f), y(kConvDim);
    conv_step(x.data(), w.data(), hist.data(), y.data());
    std::printf("conv0 %.6f expected %.6f\n", y[0], silu(0.25f));
    std::vector<float> S(kVHeads * kHeadDim * kHeadDim, 0.f);
    std::vector<float> q(kVHeads * kHeadDim, 0.f), k(kVHeads * kHeadDim, 0.f), v(kVHeads * kHeadDim, 1.f);
    std::vector<float> beta(kVHeads, 1.f), decay(kVHeads, 1.f), o(kVHeads * kHeadDim);
    q[0] = 1.f;
    k[0] = 1.f;
    deltanet_step(S.data(), q.data(), k.data(), v.data(), beta.data(), decay.data(), o.data());
    std::printf("delta o0 %.6f expected 1.000000\n", o[0]);
    return 0;
}
