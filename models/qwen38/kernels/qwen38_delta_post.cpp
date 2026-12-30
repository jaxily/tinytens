// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B DeltaNet FPU post: reads FPU o_tile ([1,48,32,128] FP32 TILE),
// computes gated RMSNorm with z and norm_w, writes bf16 output to o_root.
// 48 cores (1 V-head per core).
// Common runtime args:
//   0 o_tile_dram    (DRAM Interleaved FP32 TILE, [1,48,32,128], 4 tiles/head)
//   1 param_dram     (DRAM Interleaved, page_size 528 B: A_log, dt_bias, 0, 0, norm_w[128] f32)
//   2 z_root         (L1 on root core, 6144 bf16)
//   3 o_root         (L1 on root core, 6144 bf16 output)
//   4 tile_l1        (local L1, 16384 B = 4 FP32 tiles)
//   5 misc_l1        (local L1, 1024 B: param[528B]|z[256B]|out[256B])
//   6 root_xy        (x | (y << 8))
//   7 d_li           (DeltaNet layer index 0..47)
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

static inline float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

void kernel_main() {
    const uint32_t o_tile_dram = get_common_arg_val<uint32_t>(0);
    const uint32_t param_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t z_root = get_common_arg_val<uint32_t>(2);
    const uint32_t o_root = get_common_arg_val<uint32_t>(3);
    const uint32_t tile_l1 = get_common_arg_val<uint32_t>(4);
    const uint32_t misc_l1 = get_common_arg_val<uint32_t>(5);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(6);
    const uint32_t d_li = get_common_arg_val<uint32_t>(7);
    const uint32_t h = get_arg_val<uint32_t>(0);

    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;
    const uint32_t ghead = d_li * 48 + h;

    const uint32_t p_l1 = misc_l1;
    const uint32_t z_l1 = p_l1 + 528;
    const uint32_t out_l1 = z_l1 + 256;

    InterleavedAddrGen<true> o_ag{.bank_base_address = o_tile_dram, .page_size = 4096};
    InterleavedAddrGen<true> p_ag{.bank_base_address = param_dram, .page_size = 528};
    for (uint32_t t = 0; t < 4; t++) {
        noc_async_read(o_ag.get_noc_addr(h * 4 + t), tile_l1 + t * 4096, 4096);
    }
    noc_async_read(p_ag.get_noc_addr(ghead), p_l1, 528);
    noc_async_read(get_noc_addr(rx, ry, z_root + h * 256), z_l1, 256);
    noc_async_read_barrier();

    float ov[128];
    float so = 0.f;
    for (uint32_t t = 0; t < 4; t++) {
        const volatile tt_l1_ptr float* src = reinterpret_cast<const volatile tt_l1_ptr float*>(tile_l1 + t * 4096);
        const uint32_t base = t * 32;
        for (uint32_t j = 0; j < 16; j++) {
            float a = src[j];
            float b = src[256 + j];
            ov[base + j] = a;
            ov[base + 16 + j] = b;
            so += a * a + b * b;
        }
    }
    const float inv_o = 1.0f / __builtin_sqrtf(so / 128.0f + 1e-6f);
    const volatile tt_l1_ptr float* nw = reinterpret_cast<const volatile tt_l1_ptr float*>(p_l1) + 4;
    const volatile tt_l1_ptr uint16_t* zv = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(z_l1);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    for (uint32_t j = 0; j < 128; j++) {
        out[j] = f32_to_bf16(nw[j] * ov[j] * inv_o * silu(bf16_to_f32(zv[j])));
    }

    noc_async_write(out_l1, get_noc_addr(rx, ry, o_root + h * 256), 256);
    noc_async_write_barrier();
}

