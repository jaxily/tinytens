// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated Attention K RMSNorm (1+w) + 64-dim partial RoPE, then scatter K and V
// into TILE-layout DRAM caches [1, 4, max_len, 256] bf16 for ttnn flash-decode SDPA.
// 4 cores (1 KV head per core). Reusable for any GQA decode cache in tile layout.
// Common runtime args:
//   0 k_cache_dram   (DRAM, tile layout [1,4,max_len,256] bf16)
//   1 v_cache_dram   (DRAM, tile layout [1,4,max_len,256] bf16)
//   2 cs_dram        (DRAM Interleaved, page_size 512 B: cos[64]|sin[64] f32 at page pos)
//   3 qkn_dram       (DRAM Interleaved, page_size 1024 B: page a_li*2+1 = 1+k_norm_w[256] f32)
//   4 k_root         (L1 on root, 4*256 bf16)
//   5 v_root         (L1 on root, 4*256 bf16)
//   6 pos_root       (L1 on root, uint32 pos at [0])
//   7 scr_l1         (local L1, >= 8192 B: pos|k|v|kn|cs|tile)
//   8 root_xy
//   9 a_li
//  10 max_len        (multiple of 32)
// Per-core runtime args: 0 kvh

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
// byte offset of element (r, c) inside a 32x32 bf16 tile (4 faces of 16x16)
static inline uint32_t tile_off(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 512 + (r & 15) * 32 + (c & 15) * 2;
}

void kernel_main() {
    const uint32_t kc_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t vc_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t cs_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t qkn_dram = get_common_arg_val<uint32_t>(3);
    const uint32_t k_root = get_common_arg_val<uint32_t>(4);
    const uint32_t v_root = get_common_arg_val<uint32_t>(5);
    const uint32_t pos_root = get_common_arg_val<uint32_t>(6);
    const uint32_t scr_l1 = get_common_arg_val<uint32_t>(7);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(8);
    const uint32_t a_li = get_common_arg_val<uint32_t>(9);
    const uint32_t max_len = get_common_arg_val<uint32_t>(10);
    const uint32_t kvh = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;

    const uint32_t pos_l1 = scr_l1;
    const uint32_t k_l1 = scr_l1 + 64;
    const uint32_t v_l1 = k_l1 + 512;
    const uint32_t kn_l1 = v_l1 + 512;
    const uint32_t cs_l1 = kn_l1 + 1024;
    const uint32_t tile_l1 = cs_l1 + 512;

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
    const volatile tt_l1_ptr uint16_t* vb = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(v_l1);
    const volatile tt_l1_ptr float* kw = reinterpret_cast<const volatile tt_l1_ptr float*>(kn_l1);
    const volatile tt_l1_ptr float* cs = reinterpret_cast<const volatile tt_l1_ptr float*>(cs_l1);
    const volatile tt_l1_ptr float* sn = cs + 64;

    float kf[256];
    float s = 0.f;
    for (uint32_t i = 0; i < 256; i++) {
        kf[i] = bf16_to_f32(kb[i]);
        s += kf[i] * kf[i];
    }
    const float inv = 1.0f / __builtin_sqrtf(s / 256.0f + 1e-6f);
    for (uint32_t i = 0; i < 256; i++) kf[i] = kf[i] * inv * kw[i];
    float kr[64];
    for (uint32_t i = 0; i < 64; i++) kr[i] = kf[i];
    for (uint32_t i = 0; i < 64; i++) {
        float rot = i < 32 ? -kr[i + 32] : kr[i - 32];
        kf[i] = kr[i] * cs[i] + rot * sn[i];
    }

    const uint32_t tile_rows = max_len / 32;
    const uint32_t rr = pos & 31;
    InterleavedAddrGen<true> kc_ag{.bank_base_address = kc_dram, .page_size = 2048};
    InterleavedAddrGen<true> vc_ag{.bank_base_address = vc_dram, .page_size = 2048};
    volatile tt_l1_ptr uint16_t* tb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_l1);

    for (uint32_t tc = 0; tc < 8; tc++) {
        const uint32_t tid = (kvh * tile_rows + (pos >> 5)) * 8 + tc;
        // K
        noc_async_read(kc_ag.get_noc_addr(tid), tile_l1, 2048);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t off = tile_off(rr, j) >> 1;
            tb[off] = f32_to_bf16(kf[tc * 32 + j]);
        }
        noc_async_write(tile_l1, kc_ag.get_noc_addr(tid), 2048);
        noc_async_write_barrier();
        // V (raw)
        noc_async_read(vc_ag.get_noc_addr(tid), tile_l1, 2048);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t off = tile_off(rr, j) >> 1;
            tb[off] = vb[tc * 32 + j];
        }
        noc_async_write(tile_l1, vc_ag.get_noc_addr(tid), 2048);
        noc_async_write_barrier();
    }
}

