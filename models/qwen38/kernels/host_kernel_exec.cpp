// SPDX-License-Identifier: Apache-2.0
// Host execution of one Qwen3.8 device kernel source against the scalar golden ops.
// Build with -Dkernel_main=<name> and -DKERNEL_FILE=\"...\" plus one TEST_* flag.
// The dataflow API is stubbed. Buffers are mapped below 4 GiB because the kernels
// treat runtime args as 32-bit L1 addresses. No device is opened.
#include "qwen38_ref_ops.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>

static uint32_t g_common[16];
static uint32_t g_args[4];
template <typename T> T get_common_arg_val(uint32_t i) { return static_cast<T>(g_common[i]); }
template <typename T> T get_arg_val(uint32_t i) { return static_cast<T>(g_args[i]); }
#define tt_l1_ptr

#include KERNEL_FILE

static float frand() { return (float)rand() / (float)RAND_MAX * 2.f - 1.f; }

struct Buf {
    float* p;
    size_t n;
    explicit Buf(size_t n_) : n(n_) {
        void* m = mmap(nullptr, n * sizeof(float), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
        if (m == MAP_FAILED || (uintptr_t)m > 0xffffffffull) {
            std::perror("mmap32");
            std::exit(2);
        }
        p = static_cast<float*>(m);
    }
    float* data() { return p; }
    float& operator[](size_t i) { return p[i]; }
    void copy_from(const Buf& o) { for (size_t i = 0; i < n; i++) p[i] = o.p[i]; }
    std::vector<float> vec() const { return std::vector<float>(p, p + n); }
    void fill() { for (size_t i = 0; i < n; i++) p[i] = frand(); }
};

static uint32_t A(const Buf& b) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(b.p)); }

static double rel(const Buf& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.n; i++) {
        double d = (double)a.p[i] - (double)b[i];
        se += d * d;
        sr += (double)b[i] * b[i];
    }
    return std::sqrt(se / std::max(sr, 1e-30));
}
static double rel(const Buf& a, const Buf& b) { return rel(a, b.vec()); }

int main() {
    srand(1);
    int fails = 0;
#if defined(TEST_CONV)
    const int C = qwen38::kConvDim;
    Buf x(C), w(C * 4), h(C * 3), y(C), hg(C * 3);
    x.fill(); w.fill(); h.fill(); hg.copy_from(h);
    std::vector<float> yg(C);
    g_common[0] = A(x); g_common[1] = A(w); g_common[2] = A(h); g_common[3] = A(y);
    g_args[0] = C;
    kernel_conv();
    qwen38::conv_step(x.data(), w.data(), hg.data(), yg.data());
    double e = std::max(rel(y, yg), rel(h, hg.vec()));
    std::printf("short_conv rel %.3e\n", e);
    fails += e > 1e-6;
#elif defined(TEST_GATES)
    Buf a(48), b(48), Al(48), dt(48), beta(48), decay(48), conv(10240);
    Buf q(48 * 128), k(48 * 128), v(48 * 128);
    a.fill(); b.fill(); Al.fill(); dt.fill(); conv.fill();
    for (int i = 0; i < 48; i++) a[i] *= 15.f;
    g_common[0] = A(a); g_common[1] = A(b); g_common[2] = A(Al); g_common[3] = A(dt);
    g_common[4] = A(beta); g_common[5] = A(decay); g_common[6] = A(conv);
    g_common[7] = A(q); g_common[8] = A(k); g_common[9] = A(v);
    kernel_gates();
    std::vector<float> bg(48), dg(48), qg(48 * 128), kg(48 * 128), vg(48 * 128);
    qwen38::gates(a.data(), b.data(), Al.data(), dt.data(), bg.data(), dg.data());
    qwen38::qk_norm_expand(conv.data(), qg.data(), kg.data(), vg.data());
    double e = std::max(std::max(rel(beta, bg), rel(decay, dg)),
                        std::max(rel(q, qg), std::max(rel(k, kg), rel(v, vg))));
    std::printf("deltanet_gates rel %.3e\n", e);
    fails += e > 1e-5;
#elif defined(TEST_DELTA)
    const int H = 48, D = 128;
    Buf S(H * D * D), Sg(H * D * D), q(H * D), k(H * D), v(H * D), beta(H), decay(H), o(H * D);
    S.fill(); q.fill(); k.fill(); v.fill();
    for (int i = 0; i < H; i++) { beta[i] = 0.5f + 0.4f * frand(); decay[i] = 0.5f + 0.4f * frand(); }
    Sg.copy_from(S);
    std::vector<float> og(H * D);
    g_common[0] = A(S); g_common[1] = A(q); g_common[2] = A(k); g_common[3] = A(v);
    g_common[4] = A(beta); g_common[5] = A(decay); g_common[6] = A(o); g_args[0] = H;
    kernel_delta();
    qwen38::deltanet_step(Sg.data(), q.data(), k.data(), v.data(), beta.data(), decay.data(), og.data());
    double e = std::max(rel(o, og), rel(S, Sg));
    std::printf("deltanet_step rel %.3e\n", e);
    fails += e > 1e-5;
#elif defined(TEST_GNORM)
    Buf o(48 * 128), w(128), z(48 * 128), out(48 * 128);
    o.fill(); w.fill(); z.fill();
    g_common[0] = A(o); g_common[1] = A(w); g_common[2] = A(z); g_common[3] = A(out);
    kernel_gnorm();
    std::vector<float> og(48 * 128);
    qwen38::gated_rmsnorm(o.data(), w.data(), z.data(), og.data());
    double e = rel(out, og);
    std::printf("gated_rmsnorm rel %.3e\n", e);
    fails += e > 1e-5;
#elif defined(TEST_ATTN)
    Buf qg(24 * 512), q(24 * 256), gate(24 * 256), k(4 * 256), cs(64), sn(64);
    qg.fill(); cs.fill(); sn.fill();
    g_common[0] = A(qg); g_common[1] = A(q); g_common[2] = A(gate); g_args[0] = 0;
    kernel_attn();
    double es = 0;
    for (int h = 0; h < 24; h++)
        for (int i = 0; i < 256; i++) {
            es += std::fabs(q[h * 256 + i] - qg[h * 512 + i]);
            es += std::fabs(gate[h * 256 + i] - qg[h * 512 + 256 + i]);
        }
    Buf q0(24 * 256), k0(4 * 256);
    q0.copy_from(q); k0.fill(); k.copy_from(k0);
    g_common[0] = A(q); g_common[1] = A(k); g_common[2] = A(cs); g_common[3] = A(sn); g_args[0] = 1;
    kernel_attn();
    double er = 0, tail = 0;
    for (int h = 0; h < 24; h++) {
        std::vector<float> g(q0.data() + h * 256, q0.data() + h * 256 + 256);
        qwen38::partial_rope(g.data(), cs.data(), sn.data());
        for (int i = 0; i < 256; i++) er = std::max(er, (double)std::fabs(q[h * 256 + i] - g[i]));
        for (int i = 64; i < 256; i++) tail = std::max(tail, (double)std::fabs(q[h * 256 + i] - q0[h * 256 + i]));
    }
    for (int h = 0; h < 4; h++) {
        std::vector<float> g(k0.data() + h * 256, k0.data() + h * 256 + 256);
        qwen38::partial_rope(g.data(), cs.data(), sn.data());
        for (int i = 0; i < 256; i++) er = std::max(er, (double)std::fabs(k[h * 256 + i] - g[i]));
    }
    Buf attn(24 * 256), ag(24 * 256);
    attn.fill(); ag.copy_from(attn);
    g_common[0] = A(attn); g_common[1] = A(gate); g_args[0] = 2;
    kernel_attn();
    std::vector<float> gg = ag.vec();
    qwen38::attn_output_gate(gg.data(), gate.data());
    double eg = rel(attn, gg);
    std::printf("gated_attention split_abs %.3e rope_abs %.3e rope_tail_abs %.3e gate_rel %.3e\n", es, er, tail, eg);
    fails += (es != 0) || (er > 1e-6) || (tail != 0) || (eg > 1e-6);
#endif
    return fails ? 1 : 0;
}
