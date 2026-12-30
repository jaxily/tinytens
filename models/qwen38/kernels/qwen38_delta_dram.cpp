// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B fused DeltaNet per-head step: a/b proj, gates, Q/K L2 norm,
// recurrent S update, and gated RMSNorm. 48 cores (1 V-head per core).
// Common runtime args:
//   0 S_dram         (DRAM Interleaved, page_size 16384 B, 4 pages/head)
//   1 ab_dram        (DRAM Interleaved, page_size 10240 B, 2 pages/head: a_w, b_w bf16)
//   2 param_dram     (DRAM Interleaved, page_size 528 B: A_log, dt_bias, 0, 0, norm_w[128] f32)
//   3 h_norm_root    (L1 on root core, 5120 bf16 = 10240 B)
//   4 conv_root      (L1 on root core, 10240 f32)
//   5 z_root         (L1 on root core, 6144 bf16)
//   6 o_root         (L1 on root core, 6144 bf16 output)
//   7 S_l1           (local L1, 65536 B)
//   8 ab_l1          (local L1, 30720 B: h_norm[5120 bf16] | a_w[5120 bf16] | b_w[5120 bf16])
//   9 misc_l1        (local L1, 3072 B: q[512B]|k[512B]|v[512B]|param[528B]|z[256B]|out[256B])
//  10 root_xy        (x | (y << 8))
//  11 d_li           (DeltaNet layer index 0..47)
// Per-core runtime args:
//   0 head index h (0..47)

#include "api/dataflow/dataflow_api.h"

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &v, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }
static inline float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : __builtin_log1pf(__builtin_expf(x)); }

void kernel_main() {
    const uint32_t S_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t ab_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t param_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t h_norm_root = get_common_arg_val<uint32_t>(3);
    const uint32_t conv_root = get_common_arg_val<uint32_t>(4);
    const uint32_t z_root = get_common_arg_val<uint32_t>(5);
    const uint32_t o_root = get_common_arg_val<uint32_t>(6);
    const uint32_t S_l1 = get_common_arg_val<uint32_t>(7);
    const uint32_t ab_l1 = get_common_arg_val<uint32_t>(8);
    const uint32_t misc_l1 = get_common_arg_val<uint32_t>(9);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(10);
    const uint32_t d_li = get_common_arg_val<uint32_t>(11);
    const uint32_t h = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;
    const uint32_t qkh = h / 3;
    const uint32_t ghead = d_li * 48 + h;

    constexpr uint32_t H_DIM = 5120;
    constexpr uint32_t H_BYTES = H_DIM * 2;  // 10240
    constexpr uint32_t D = 128;

    const uint32_t h_l1 = ab_l1;
    const uint32_t aw_l1 = ab_l1 + H_BYTES;
    const uint32_t bw_l1 = aw_l1 + H_BYTES;

    const uint32_t q_l1 = misc_l1;
    const uint32_t k_l1 = q_l1 + 512;
    const uint32_t v_l1 = k_l1 + 512;
    const uint32_t p_l1 = v_l1 + 512;
    const uint32_t z_l1 = p_l1 + 528;
    const uint32_t out_l1 = z_l1 + 256;

    InterleavedAddrGen<true> s_ag{.bank_base_address = S_dram, .page_size = 16384};
    InterleavedAddrGen<true> ab_ag{.bank_base_address = ab_dram, .page_size = H_BYTES};
    InterleavedAddrGen<true> p_ag{.bank_base_address = param_dram, .page_size = 528};

    for (uint32_t p = 0; p < 4; p++) {
        noc_async_read(s_ag.get_noc_addr(ghead * 4 + p), S_l1 + p * 16384, 16384);
    }
    noc_async_read(ab_ag.get_noc_addr(ghead * 2 + 0), aw_l1, H_BYTES);
    noc_async_read(ab_ag.get_noc_addr(ghead * 2 + 1), bw_l1, H_BYTES);
    noc_async_read(p_ag.get_noc_addr(ghead), p_l1, 528);

    noc_async_read(get_noc_addr(rx, ry, h_norm_root), h_l1, H_BYTES);
    noc_async_read(get_noc_addr(rx, ry, conv_root + qkh * 512), q_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, conv_root + 8192 + qkh * 512), k_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, conv_root + 16384 + h * 512), v_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, z_root + h * 256), z_l1, 256);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* hv = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(h_l1);
    const volatile tt_l1_ptr uint16_t* aw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(aw_l1);
    const volatile tt_l1_ptr uint16_t* bw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(bw_l1);
    float a_val = 0.f, b_val = 0.f;
    for (uint32_t i = 0; i < H_DIM; i++) {
        float x = bf16_to_f32(hv[i]);
        a_val += x * bf16_to_f32(aw[i]);
        b_val += x * bf16_to_f32(bw[i]);
    }

    const volatile tt_l1_ptr float* prm = reinterpret_cast<const volatile tt_l1_ptr float*>(p_l1);
    const float A_log = prm[0];
    const float dt_bias = prm[1];
    const volatile tt_l1_ptr float* nw = prm + 4;

    const float beta = sigmoid(b_val);
    const float decay = __builtin_expf(-__builtin_expf(A_log) * softplus(a_val + dt_bias));

    const volatile tt_l1_ptr float* qr = reinterpret_cast<const volatile tt_l1_ptr float*>(q_l1);
    const volatile tt_l1_ptr float* kr = reinterpret_cast<const volatile tt_l1_ptr float*>(k_l1);
    const volatile tt_l1_ptr float* vr = reinterpret_cast<const volatile tt_l1_ptr float*>(v_l1);

    float qv[D], kv[D], vv[D];
    float sq = 0.f, sk = 0.f;
    for (uint32_t i = 0; i < D; i++) {
        float qi = qr[i], ki = kr[i];
        qv[i] = qi; kv[i] = ki; vv[i] = vr[i];
        sq += qi * qi;
        sk += ki * ki;
    }
    const float iq = (1.0f / __builtin_sqrtf(sq + 1e-6f)) * (1.0f / __builtin_sqrtf(128.0f));
    const float ik = 1.0f / __builtin_sqrtf(sk + 1e-6f);
    for (uint32_t i = 0; i < D; i++) {
        qv[i] *= iq;
        kv[i] *= ik;
    }

    volatile tt_l1_ptr float* S = reinterpret_cast<volatile tt_l1_ptr float*>(S_l1);
    float delta[D];
    for (uint32_t i = 0; i < D * D; i++) S[i] = S[i] * decay;
    for (uint32_t j = 0; j < D; j++) {
        float mem = 0.f;
        for (uint32_t i = 0; i < D; i++) mem += S[i * D + j] * kv[i];
        delta[j] = (vv[j] - mem) * beta;
    }
    for (uint32_t i = 0; i < D; i++) {
        const float ki = kv[i];
        for (uint32_t j = 0; j < D; j++) S[i * D + j] = S[i * D + j] + ki * delta[j];
    }

    float ov[D];
    float so = 0.f;
    for (uint32_t j = 0; j < D; j++) {
        float acc = 0.f;
        for (uint32_t i = 0; i < D; i++) acc += S[i * D + j] * qv[i];
        ov[j] = acc;
        so += acc * acc;
    }
    const float inv_o = 1.0f / __builtin_sqrtf(so / 128.0f + 1e-6f);
    const volatile tt_l1_ptr uint16_t* zv = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(z_l1);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    for (uint32_t j = 0; j < D; j++) {
        out[j] = f32_to_bf16(nw[j] * ov[j] * inv_o * silu(bf16_to_f32(zv[j])));
    }

    for (uint32_t p = 0; p < 4; p++) {
        noc_async_write(S_l1 + p * 16384, s_ag.get_noc_addr(ghead * 4 + p), 16384);
    }
    noc_async_write(out_l1, get_noc_addr(rx, ry, o_root + h * 256), 256);
    noc_async_write_barrier();
}
