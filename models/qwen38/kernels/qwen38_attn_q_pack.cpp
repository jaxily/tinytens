// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated Attention Q RMSNorm (1+w) + 64-dim partial RoPE for 24 Q heads,
// packed into TILE-layout DRAM [1, 4, 32, 256] bf16 (batch = KV head, row = h % 6)
// for batched-MQA flash decode; the 24 output gates are packed the same way.
// 4 cores, core b owns Q heads 6b..6b+5 and writes only batch b's tiles.
// Common runtime args:
//   0 qg_root        (L1 on root, 24*512 bf16: per head q[256]|gate[256])
//   1 qkn_dram       (DRAM Interleaved, page_size 1024 B: page a_li*2+0 = 1+q_norm_w[256] f32)
//   2 cs_dram        (DRAM Interleaved, page_size 512 B)
//   3 pos_root       (L1 on root, uint32)
//   4 q_tile_dram    (DRAM tile [1,1,32,256] bf16)
//   5 gate_tile_dram (DRAM tile [1,1,32,256] bf16)
//   6 scr_l1         (local L1 per core, >= 64 KiB: pos 64 | qg 24576 | qn 1024 | cs 512 | qtiles 16384 | gtiles 16384)
// Per-core runtime args: 0 kv group b
//   7 root_xy
//   8 a_li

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
static inline uint32_t tile_off(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 512 + (r & 15) * 32 + (c & 15) * 2;
}

void kernel_main() {
    const uint32_t qg_root = get_common_arg_val<uint32_t>(0);
    const uint32_t qkn_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t cs_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t pos_root = get_common_arg_val<uint32_t>(3);
    const uint32_t q_tile = get_common_arg_val<uint32_t>(4);
    const uint32_t g_tile = get_common_arg_val<uint32_t>(5);
    const uint32_t scr_l1 = get_common_arg_val<uint32_t>(6);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(7);
    const uint32_t a_li = get_common_arg_val<uint32_t>(8);
    const uint32_t b = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;

    const uint32_t pos_l1 = scr_l1;
    const uint32_t qg_l1 = scr_l1 + 64;
    const uint32_t qn_l1 = qg_l1 + 24576;
    const uint32_t cs_l1 = qn_l1 + 1024;
    const uint32_t qt_l1 = cs_l1 + 512;
    const uint32_t gt_l1 = qt_l1 + 16384;

    noc_async_read(get_noc_addr(rx, ry, pos_root), pos_l1, 64);
    noc_async_read(get_noc_addr(rx, ry, qg_root), qg_l1, 24576);
    InterleavedAddrGen<true> qkn_ag{.bank_base_address = qkn_dram, .page_size = 1024};
    noc_async_read(qkn_ag.get_noc_addr(a_li * 2 + 0), qn_l1, 1024);
    noc_async_read_barrier();
    const uint32_t pos = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1);
    InterleavedAddrGen<true> cs_ag{.bank_base_address = cs_dram, .page_size = 512};
    noc_async_read(cs_ag.get_noc_addr(pos), cs_l1, 512);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* qg = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(qg_l1);
    const volatile tt_l1_ptr float* qw = reinterpret_cast<const volatile tt_l1_ptr float*>(qn_l1);
    const volatile tt_l1_ptr float* cs = reinterpret_cast<const volatile tt_l1_ptr float*>(cs_l1);
    const volatile tt_l1_ptr float* sn = cs + 64;

    volatile tt_l1_ptr uint32_t* qz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qt_l1);
    for (uint32_t i = 0; i < 2 * 4096; i++) qz[i] = 0;
    volatile tt_l1_ptr uint16_t* qt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(qt_l1);
    volatile tt_l1_ptr uint16_t* gt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gt_l1);

    for (uint32_t h = b * 6; h < b * 6 + 6; h++) {
        const volatile tt_l1_ptr uint16_t* qgb = qg + h * 512;
        float qf[256];
        float sq = 0.f;
        for (uint32_t i = 0; i < 256; i++) {
            qf[i] = bf16_to_f32(qgb[i]);
            sq += qf[i] * qf[i];
        }
        const float inv = 1.0f / __builtin_sqrtf(sq / 256.0f + 1e-6f);
        for (uint32_t i = 0; i < 256; i++) qf[i] = qf[i] * inv * qw[i];
        float qr[64];
        for (uint32_t i = 0; i < 64; i++) qr[i] = qf[i];
        for (uint32_t i = 0; i < 64; i++) {
            float rot = i < 32 ? -qr[i + 32] : qr[i - 32];
            qf[i] = qr[i] * cs[i] + rot * sn[i];
        }
        for (uint32_t d = 0; d < 256; d++) {
            uint32_t tc = d >> 5;
            uint32_t off = (tile_off(h % 6, d & 31) >> 1) + tc * 1024;
            qt[off] = f32_to_bf16(qf[d]);
            gt[off] = qgb[256 + d];
        }
    }

    InterleavedAddrGen<true> q_ag{.bank_base_address = q_tile, .page_size = 2048};
    InterleavedAddrGen<true> g_ag{.bank_base_address = g_tile, .page_size = 2048};
    for (uint32_t tc = 0; tc < 8; tc++) {
        noc_async_write(qt_l1 + tc * 2048, q_ag.get_noc_addr(b * 8 + tc), 2048);
        noc_async_write(gt_l1 + tc * 2048, g_ag.get_noc_addr(b * 8 + tc), 2048);
    }
    noc_async_write_barrier();
}

