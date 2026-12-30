// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated Attention KV norm + partial RoPE (64 dims) + DRAM cache append.
// 4 cores (1 KV-head per core).
// Common runtime args:
//   0 kv_dram        (DRAM Interleaved, page_size 512 B: page = ((a_li*4+kvh)*max_len + pos)*2 + {0:K,1:V})
//   1 cs_dram        (DRAM Interleaved, page_size 512 B: cos[64]|sin[64] f32 at page pos)
//   2 qkn_dram       (DRAM Interleaved, page_size 1024 B: page a_li*2+1 = 1+k_norm_w[256] f32)
//   3 k_root         (L1 on root, 4*256 bf16)
//   4 v_root         (L1 on root, 4*256 bf16)
//   5 pos_root       (L1 on root, uint32 pos at [0])
//   6 scr_l1         (local L1, 4096 B)
//   7 root_xy        (x | (y << 8))
//   8 a_li           (Attention layer index 0..15)
//   9 max_len        (KV cache length)
// Per-core runtime args:
//   0 kvh (0..3)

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

void kernel_main() {
    const uint32_t kv_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t cs_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t qkn_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t k_root = get_common_arg_val<uint32_t>(3);
    const uint32_t v_root = get_common_arg_val<uint32_t>(4);
    const uint32_t pos_root = get_common_arg_val<uint32_t>(5);
    const uint32_t scr_l1 = get_common_arg_val<uint32_t>(6);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(7);
    const uint32_t a_li = get_common_arg_val<uint32_t>(8);
    const uint32_t max_len = get_common_arg_val<uint32_t>(9);
    const uint32_t kvh = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;

    const uint32_t pos_l1 = scr_l1;
    const uint32_t k_l1 = scr_l1 + 64;
    const uint32_t v_l1 = k_l1 + 512;
    const uint32_t kn_l1 = v_l1 + 512;
    const uint32_t cs_l1 = kn_l1 + 1024;

    noc_async_read(get_noc_addr(rx, ry, pos_root), pos_l1, 64);
    noc_async_read(get_noc_addr(rx, ry, k_root + kvh * 512), k_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, v_root + kvh * 512), v_l1, 512);
    InterleavedAddrGen<true> qkn_ag{.bank_base_address = qkn_dram, .page_size = 1024};
    noc_async_read(qkn_ag.get_noc_addr(a_li * 2 + 1), kn_l1, 1024);
    noc_async_read_barrier();

    const uint32_t pos = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1);
    InterleavedAddrGen<true> cs_ag{.bank_base_address = cs_dram, .page_size = 512};
    noc_async_read(cs_ag.get_noc_addr(pos), cs_l1, 512);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* kb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k_l1);
    const volatile tt_l1_ptr float* kw = reinterpret_cast<const volatile tt_l1_ptr float*>(kn_l1);
    const volatile tt_l1_ptr float* cs = reinterpret_cast<const volatile tt_l1_ptr float*>(cs_l1);
    const volatile tt_l1_ptr float* sn = cs + 64;

    float kf[256];
    float s = 0.f;
    for (uint32_t i = 0; i < 256; i++) {
        float x = bf16_to_f32(kb[i]);
        kf[i] = x;
        s += x * x;
    }
    const float inv = 1.0f / __builtin_sqrtf(s / 256.0f + 1e-6f);
    for (uint32_t i = 0; i < 256; i++) kf[i] = kf[i] * inv * kw[i];
    float kr[64];
    for (uint32_t i = 0; i < 64; i++) kr[i] = kf[i];
    for (uint32_t i = 0; i < 64; i++) {
        float rot = i < 32 ? -kr[i + 32] : kr[i - 32];
        kf[i] = kr[i] * cs[i] + rot * sn[i];
    }
    for (uint32_t i = 0; i < 256; i++) kb[i] = f32_to_bf16(kf[i]);

    InterleavedAddrGen<true> kv_ag{.bank_base_address = kv_dram, .page_size = 512};
    const uint32_t base = ((a_li * 4 + kvh) * max_len + pos) * 2;
    noc_async_write(k_l1, kv_ag.get_noc_addr(base + 0), 512);
    noc_async_write(v_l1, kv_ag.get_noc_addr(base + 1), 512);
    noc_async_write_barrier();
}
