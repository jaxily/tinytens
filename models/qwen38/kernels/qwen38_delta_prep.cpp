// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet FPU prep: reads FPU in_proj_a/b output, computes decay & beta,
// Q/K L2 norm + 1/sqrt(128) Q scale, and packs q, k, v, kb=(beta*k)^T, dec tiles for Tensix FPU.
// 48 cores (1 V-head per core).
// Common runtime args:
//   0 ab_out_dram    (DRAM Interleaved FP32 TILE, page_size 4096 B, 3 tiles: [1,1,32,96])
//   1 param_dram     (DRAM Interleaved, page_size 528 B: A_log, dt_bias, 0, 0, norm_w[128] f32)
//   2 conv_root      (L1 on root core, 10240 f32)
//   3 q_tile_dram    (DRAM Interleaved FP32 TILE, [1,48,32,128], 4 tiles/head)
//   4 k_tile_dram    (DRAM Interleaved FP32 TILE, [1,48,32,128], 4 tiles/head)
//   5 v_tile_dram    (DRAM Interleaved FP32 TILE, [1,48,32,128], 4 tiles/head)
//   6 kb_tile_dram   (DRAM Interleaved FP32 TILE, [1,48,128,32], 4 tiles/head)
//   7 dec_tile_dram  (DRAM Interleaved FP32 TILE, [1,48,1,1], 1 tile/head)
//   8 tile_l1        (local L1, 20480 B = 5 FP32 tiles: 4 write tiles + 1 ab read tile)
//   9 misc_l1        (local L1, 3072 B: q[512B]|k[512B]|v[512B]|param[528B])
//  10 root_xy        (x | (y << 8))
//  11 d_li           (DeltaNet layer index 0..47)
// Per-core runtime args:
//   0 head index h (0..47)

#include "api/dataflow/dataflow_api.h"

static inline float sigmoid(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : __builtin_log1pf(__builtin_expf(x)); }

static inline float read_tile_row0(const volatile tt_l1_ptr float* tile, uint32_t col_in_tile) {
    return col_in_tile < 16 ? tile[col_in_tile] : tile[256 + (col_in_tile - 16)];
}

void kernel_main() {
    const uint32_t ab_out_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t param_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t conv_root = get_common_arg_val<uint32_t>(2);
    const uint32_t q_tile_dram = get_common_arg_val<uint32_t>(3);
    const uint32_t k_tile_dram = get_common_arg_val<uint32_t>(4);
    const uint32_t v_tile_dram = get_common_arg_val<uint32_t>(5);
    const uint32_t kb_tile_dram = get_common_arg_val<uint32_t>(6);
    const uint32_t dec_tile_dram = get_common_arg_val<uint32_t>(7);
    const uint32_t tile_l1 = get_common_arg_val<uint32_t>(8);
    const uint32_t misc_l1 = get_common_arg_val<uint32_t>(9);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(10);
    const uint32_t d_li = get_common_arg_val<uint32_t>(11);
    const uint32_t h = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;
    const uint32_t qkh = h / 3;
    const uint32_t ghead = d_li * 48 + h;

    const uint32_t q_l1 = misc_l1;
    const uint32_t k_l1 = q_l1 + 512;
    const uint32_t v_l1 = k_l1 + 512;
    const uint32_t p_l1 = v_l1 + 512;

    const uint32_t ab_a_l1 = tile_l1 + 4 * 4096;
    const uint32_t ab_b_l1 = tile_l1 + 5 * 4096;

    InterleavedAddrGen<true> ab_ag{.bank_base_address = ab_out_dram, .page_size = 4096};
    InterleavedAddrGen<true> p_ag{.bank_base_address = param_dram, .page_size = 528};

    const uint32_t a_tid = h / 32;
    const uint32_t b_tid = (48 + h) / 32;
    noc_async_read(ab_ag.get_noc_addr(a_tid), ab_a_l1, 4096);
    noc_async_read(ab_ag.get_noc_addr(b_tid), ab_b_l1, 4096);
    noc_async_read(p_ag.get_noc_addr(ghead), p_l1, 528);
    noc_async_read(get_noc_addr(rx, ry, conv_root + qkh * 512), q_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, conv_root + 8192 + qkh * 512), k_l1, 512);
    noc_async_read(get_noc_addr(rx, ry, conv_root + 16384 + h * 512), v_l1, 512);

    // Zero 4 output tiles in L1 while reads are in flight
    volatile tt_l1_ptr uint32_t* tz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    for (uint32_t i = 0; i < 4 * 1024; i++) tz[i] = 0;

    noc_async_read_barrier();

    const volatile tt_l1_ptr float* ab_a = reinterpret_cast<const volatile tt_l1_ptr float*>(ab_a_l1);
    const volatile tt_l1_ptr float* ab_b = reinterpret_cast<const volatile tt_l1_ptr float*>(ab_b_l1);
    const float a_val = read_tile_row0(ab_a, h % 32);
    const float b_val = read_tile_row0(ab_b, (48 + h) % 32);

    const volatile tt_l1_ptr float* prm = reinterpret_cast<const volatile tt_l1_ptr float*>(p_l1);
    const float beta = sigmoid(b_val);
    const float decay = __builtin_expf(-__builtin_expf(prm[0]) * softplus(a_val + prm[1]));

    const volatile tt_l1_ptr float* qr = reinterpret_cast<const volatile tt_l1_ptr float*>(q_l1);
    const volatile tt_l1_ptr float* kr = reinterpret_cast<const volatile tt_l1_ptr float*>(k_l1);
    const volatile tt_l1_ptr float* vr = reinterpret_cast<const volatile tt_l1_ptr float*>(v_l1);

    float qv[128], kv[128], vv[128];
    float sq = 0.f, sk = 0.f;
    for (uint32_t i = 0; i < 128; i++) {
        float qi = qr[i], ki = kr[i];
        qv[i] = qi; kv[i] = ki; vv[i] = vr[i];
        sq += qi * qi;
        sk += ki * ki;
    }
    const float iq = (1.0f / __builtin_sqrtf(sq + 1e-6f)) * (1.0f / __builtin_sqrtf(128.0f));
    const float ik = 1.0f / __builtin_sqrtf(sk + 1e-6f);
    for (uint32_t i = 0; i < 128; i++) {
        qv[i] *= iq;
        kv[i] *= ik;
    }

    InterleavedAddrGen<true> q_ag{.bank_base_address = q_tile_dram, .page_size = 4096};
    InterleavedAddrGen<true> k_ag{.bank_base_address = k_tile_dram, .page_size = 4096};
    InterleavedAddrGen<true> v_ag{.bank_base_address = v_tile_dram, .page_size = 4096};
    InterleavedAddrGen<true> kb_ag{.bank_base_address = kb_tile_dram, .page_size = 4096};
    InterleavedAddrGen<true> dec_ag{.bank_base_address = dec_tile_dram, .page_size = 4096};

    auto write_row0_4tiles = [&](const float* vec, const InterleavedAddrGen<true>& ag) {
        for (uint32_t t = 0; t < 4; t++) {
            volatile tt_l1_ptr float* dst = reinterpret_cast<volatile tt_l1_ptr float*>(tile_l1 + t * 4096);
            const uint32_t base = t * 32;
            for (uint32_t j = 0; j < 16; j++) {
                dst[j] = vec[base + j];
                dst[256 + j] = vec[base + 16 + j];
            }
            noc_async_write(tile_l1 + t * 4096, ag.get_noc_addr(h * 4 + t), 4096);
        }
        noc_async_write_barrier();
    };

    write_row0_4tiles(qv, q_ag);
    write_row0_4tiles(kv, k_ag);
    write_row0_4tiles(vv, v_ag);

    // Clear row 0 entries before writing col 0 for kb = (beta * k)^T
    for (uint32_t t = 0; t < 4; t++) {
        volatile tt_l1_ptr float* dst = reinterpret_cast<volatile tt_l1_ptr float*>(tile_l1 + t * 4096);
        for (uint32_t j = 0; j < 16; j++) {
            dst[j] = 0.0f;
            dst[256 + j] = 0.0f;
        }
        const uint32_t base = t * 32;
        for (uint32_t r = 0; r < 16; r++) {
            dst[r * 16] = kv[base + r] * beta;
            dst[512 + r * 16] = kv[base + 16 + r] * beta;
        }
        noc_async_write(tile_l1 + t * 4096, kb_ag.get_noc_addr(h * 4 + t), 4096);
    }
    noc_async_write_barrier();

    // Write dec scalar tile (reuse tile 0: clear col 0 entries first)
    volatile tt_l1_ptr float* d0 = reinterpret_cast<volatile tt_l1_ptr float*>(tile_l1);
    for (uint32_t r = 0; r < 16; r++) {
        d0[r * 16] = 0.0f;
        d0[512 + r * 16] = 0.0f;
    }
    d0[0] = decay;
    noc_async_write(tile_l1, dec_ag.get_noc_addr(h), 4096);
    noc_async_write_barrier();
}

