// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B depthwise causal conv1d (kernel 4) + SiLU, 32-core parallel, DRAM-backed.
// Also optionally packs local h_norm[5120 bf16] into x_tile_dram ([1,1,32,5120] BF16 TILE_LAYOUT)
// for FPU in_proj_a/b matmul (5 tiles per core).
// Each core c (0..31) owns 320 channels (10240 total).
// Common runtime args:
//   0 qkv_l1_addr    (local L1, 320 bf16 = 640 B)
//   1 conv_w_dram    (DRAM Interleaved, page_size 5120 B, page = d_li*32 + c)
//   2 conv_h_dram    (DRAM Interleaved, page_size 3840 B, page = d_li*32 + c)
//   3 scratch_l1     (local L1, 12288 B: w[1280 f32] | h[960 f32] | out[320 f32] | tile[1024 bf16])
//   4 conv_out_root  (L1 on root core, 10240 f32)
//   5 root_xy        (x | (y << 8))
//   6 d_li           (DeltaNet layer index 0..47)
//   7 h_norm_l1      (local L1, 5120 bf16, 0 to skip x_tile pack)
//   8 x_tile_dram    (DRAM Interleaved, page_size 2048 B, 160 tiles)
// Per-core runtime args:
//   0 core_idx c (0..31)

#include "api/dataflow/dataflow_api.h"

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &v, 4);
    return f;
}

static inline float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

void kernel_main() {
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_dram = get_common_arg_val<uint32_t>(1);
    const uint32_t h_dram = get_common_arg_val<uint32_t>(2);
    const uint32_t scr_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_root = get_common_arg_val<uint32_t>(4);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(5);
    const uint32_t d_li = get_common_arg_val<uint32_t>(6);
    const uint32_t h_norm_l1 = get_common_arg_val<uint32_t>(7);
    const uint32_t x_tile_dram = get_common_arg_val<uint32_t>(8);
    const uint32_t c = get_arg_val<uint32_t>(0);

    constexpr uint32_t CH = 320;
    constexpr uint32_t W_BYTES = CH * 4 * 4;  // 5120
    constexpr uint32_t H_BYTES = CH * 3 * 4;  // 3840
    constexpr uint32_t O_BYTES = CH * 4;      // 1280

    const uint32_t w_l1 = scr_addr;
    const uint32_t h_l1 = w_l1 + W_BYTES;
    const uint32_t o_l1 = h_l1 + H_BYTES;
    const uint32_t t_l1 = o_l1 + O_BYTES;  // 2048 B for BF16 tile pack

    const uint32_t page = d_li * 32 + c;
    InterleavedAddrGen<true> w_ag{.bank_base_address = w_dram, .page_size = W_BYTES};
    InterleavedAddrGen<true> h_ag{.bank_base_address = h_dram, .page_size = H_BYTES};
    noc_async_read(w_ag.get_noc_addr(page), w_l1, W_BYTES);
    noc_async_read(h_ag.get_noc_addr(page), h_l1, H_BYTES);

    // Overlap x_tile packing while DRAM reads are in flight
    if (x_tile_dram != 0) {
        volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t_l1);
        for (uint32_t i = 0; i < 512; i++) t32[i] = 0;
        const volatile tt_l1_ptr uint16_t* hn = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(h_norm_l1);
        volatile tt_l1_ptr uint16_t* t16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t_l1);
        InterleavedAddrGen<true> x_ag{.bank_base_address = x_tile_dram, .page_size = 2048};
        for (uint32_t k = 0; k < 5; k++) {
            uint32_t tid = c * 5 + k;
            uint32_t base = tid * 32;
            for (uint32_t j = 0; j < 16; j++) {
                t16[j] = hn[base + j];
                t16[256 + j] = hn[base + 16 + j];
            }
            noc_async_write(t_l1, x_ag.get_noc_addr(tid), 2048);
            noc_async_write_barrier();
        }
    }

    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* qkv = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(qkv_addr);
    const volatile tt_l1_ptr float* w = reinterpret_cast<const volatile tt_l1_ptr float*>(w_l1);
    volatile tt_l1_ptr float* h = reinterpret_cast<volatile tt_l1_ptr float*>(h_l1);
    volatile tt_l1_ptr float* o = reinterpret_cast<volatile tt_l1_ptr float*>(o_l1);

    for (uint32_t ch = 0; ch < CH; ch++) {
        float x = bf16_to_f32(qkv[ch]);
        float h0 = h[ch * 3 + 0];
        float h1 = h[ch * 3 + 1];
        float h2 = h[ch * 3 + 2];
        float acc = h0 * w[ch * 4 + 0] + h1 * w[ch * 4 + 1] + h2 * w[ch * 4 + 2] + x * w[ch * 4 + 3];
        h[ch * 3 + 0] = h1;
        h[ch * 3 + 1] = h2;
        h[ch * 3 + 2] = x;
        o[ch] = silu(acc);
    }

    noc_async_write(h_l1, h_ag.get_noc_addr(page), H_BYTES);
    uint32_t rx = root_xy & 0xFF;
    uint32_t ry = root_xy >> 8;
    noc_async_write(o_l1, get_noc_addr(rx, ry, out_root + c * O_BYTES), O_BYTES);
    noc_async_write_barrier();
}

