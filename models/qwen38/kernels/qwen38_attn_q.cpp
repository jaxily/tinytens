// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated Attention Q split, Q norm, partial RoPE (64 dims),
// FP32 online-softmax decode attention over DRAM KV cache, and output gate.
// 24 cores (1 Q-head per core).
// Common runtime args:
//   0 kv_dram        (DRAM Interleaved, page_size 512 B)
//   1 cs_dram        (DRAM Interleaved, page_size 512 B)
//   2 qkn_dram       (DRAM Interleaved, page_size 1024 B: page a_li*2+0 = 1+q_norm_w[256] f32)
//   3 qg_root        (L1 on root, 24*512 bf16)
//   4 o_root         (L1 on root, 24*256 bf16 output)
//   5 pos_root       (L1 on root, uint32 pos at [0])
//   6 scr_l1         (local L1, 24576 B)
//   7 root_xy        (x | (y << 8))
//   8 a_li           (Attention layer index 0..15)
//   9 max_len        (KV cache length)
// Per-core runtime args:
//   0 qh (0..23)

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

void kernel_main() {
    const uint32_t kv_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t cs_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t qkn_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t qg_root = get_common_arg_val<uint32_t>(3);
    const uint32_t o_root = get_common_arg_val<uint32_t>(4);
    const uint32_t pos_root = get_common_arg_val<uint32_t>(5);
    const uint32_t scr_l1 = get_common_arg_val<uint32_t>(6);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(7);
    const uint32_t a_li = get_common_arg_val<uint32_t>(8);
    const uint32_t max_len = get_common_arg_val<uint32_t>(9);
    const uint32_t qh = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;
    const uint32_t kvh = qh / 6;

    const uint32_t pos_l1 = scr_l1;
    const uint32_t qg_l1 = scr_l1 + 64;        // 1024 B
    const uint32_t qn_l1 = qg_l1 + 1024;       // 1024 B
    const uint32_t cs_l1 = qn_l1 + 1024;       // 512 B
    const uint32_t out_l1 = cs_l1 + 512;       // 512 B
    const uint32_t kv_l1 = out_l1 + 512;       // 16384 B (16 tokens * 2 * 512 B)

    noc_async_read(get_noc_addr(rx, ry, pos_root), pos_l1, 64);
    noc_async_read(get_noc_addr(rx, ry, qg_root + qh * 1024), qg_l1, 1024);
    InterleavedAddrGen<true> qkn_ag{.bank_base_address = qkn_dram, .page_size = 1024};
    noc_async_read(qkn_ag.get_noc_addr(a_li * 2 + 0), qn_l1, 1024);
    noc_async_read_barrier();

    const uint32_t pos = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1);
    InterleavedAddrGen<true> cs_ag{.bank_base_address = cs_dram, .page_size = 512};
    noc_async_read(cs_ag.get_noc_addr(pos), cs_l1, 512);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* qgb = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(qg_l1);
    const volatile tt_l1_ptr float* qw = reinterpret_cast<const volatile tt_l1_ptr float*>(qn_l1);
    const volatile tt_l1_ptr float* cs = reinterpret_cast<const volatile tt_l1_ptr float*>(cs_l1);
    const volatile tt_l1_ptr float* sn = cs + 64;

    float qf[256];
    float sq = 0.f;
    for (uint32_t i = 0; i < 256; i++) {
        float x = bf16_to_f32(qgb[i]);
        qf[i] = x;
        sq += x * x;
    }
    const float inv = 1.0f / __builtin_sqrtf(sq / 256.0f + 1e-6f);
    for (uint32_t i = 0; i < 256; i++) qf[i] = qf[i] * inv * qw[i];
    float qr[64];
    for (uint32_t i = 0; i < 64; i++) qr[i] = qf[i];
    for (uint32_t i = 0; i < 64; i++) {
        float rot = i < 32 ? -qr[i + 32] : qr[i - 32];
        qf[i] = qr[i] * cs[i] + rot * sn[i];
    }

    InterleavedAddrGen<true> kv_ag{.bank_base_address = kv_dram, .page_size = 512};
    const uint32_t head_base = (a_li * 4 + kvh) * max_len * 2;
    const uint32_t T = pos + 1;
    constexpr uint32_t BLK = 16;

    float m = -1e30f;
    float l = 0.f;
    float acc[256];
    for (uint32_t i = 0; i < 256; i++) acc[i] = 0.f;

    for (uint32_t t0 = 0; t0 < T; t0 += BLK) {
        uint32_t cnt = (t0 + BLK <= T) ? BLK : (T - t0);
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t p = head_base + (t0 + j) * 2;
            noc_async_read(kv_ag.get_noc_addr(p + 0), kv_l1 + j * 1024, 512);
            noc_async_read(kv_ag.get_noc_addr(p + 1), kv_l1 + j * 1024 + 512, 512);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < cnt; j++) {
            const volatile tt_l1_ptr uint16_t* kb = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(kv_l1 + j * 1024);
            const volatile tt_l1_ptr uint16_t* vb = kb + 256;
            float dot = 0.f;
            for (uint32_t i = 0; i < 256; i++) dot += qf[i] * bf16_to_f32(kb[i]);
            float s = dot * (1.0f / 16.0f);
            float m_new = s > m ? s : m;
            float alpha = __builtin_expf(m - m_new);
            float pw = __builtin_expf(s - m_new);
            l = l * alpha + pw;
            for (uint32_t i = 0; i < 256; i++) acc[i] = acc[i] * alpha + pw * bf16_to_f32(vb[i]);
            m = m_new;
        }
    }

    const float inv_l = 1.0f / l;
    volatile tt_l1_ptr uint16_t* ob = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    for (uint32_t i = 0; i < 256; i++) {
        float g = sigmoid(bf16_to_f32(qgb[256 + i]));
        ob[i] = f32_to_bf16(acc[i] * inv_l * g);
    }

    noc_async_write(out_l1, get_noc_addr(rx, ry, o_root + qh * 512), 512);
    noc_async_write_barrier();
}
