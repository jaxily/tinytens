// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B depthwise causal conv1d (kernel 4) + SiLU, 32-core parallel, DRAM-backed.
// Each core c (0..31) owns 320 channels (10240 total).
// Common runtime args:
//   0 qkv_l1_addr    (local L1, 320 bf16 = 640 B)
//   1 conv_w_dram    (DRAM Interleaved, page_size 5120 B, page = d_li*32 + c)
//   2 conv_h_dram    (DRAM Interleaved, page_size 3840 B, page = d_li*32 + c)
//   3 scratch_l1     (local L1, 10240 B: w[1280 f32] | h[960 f32] | out[320 f32])
//   4 conv_out_root  (L1 on root core, 10240 f32)
//   5 root_xy        (x | (y << 8))
//   6 d_li           (DeltaNet layer index 0..47)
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
    const uint32_t c = get_arg_val<uint32_t>(0);

    constexpr uint32_t CH = 320;
    constexpr uint32_t W_BYTES = CH * 4 * 4;  // 5120
    constexpr uint32_t H_BYTES = CH * 3 * 4;  // 3840
    constexpr uint32_t O_BYTES = CH * 4;      // 1280

    const uint32_t w_l1 = scr_addr;
    const uint32_t h_l1 = scr_addr + W_BYTES;
    const uint32_t o_l1 = h_l1 + H_BYTES;

    InterleavedAddrGen<true> w_ag{.bank_base_address = w_dram, .page_size = W_BYTES};
    InterleavedAddrGen<true> h_ag{.bank_base_address = h_dram, .page_size = H_BYTES};
    const uint32_t page = d_li * 32 + c;

    noc_async_read(w_ag.get_noc_addr(page), w_l1, W_BYTES);
    noc_async_read(h_ag.get_noc_addr(page), h_l1, H_BYTES);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* x = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(qkv_addr);
    const volatile tt_l1_ptr float* w = reinterpret_cast<const volatile tt_l1_ptr float*>(w_l1);
    volatile tt_l1_ptr float* h = reinterpret_cast<volatile tt_l1_ptr float*>(h_l1);
    volatile tt_l1_ptr float* o = reinterpret_cast<volatile tt_l1_ptr float*>(o_l1);

    for (uint32_t i = 0; i < CH; i++) {
        float xi = bf16_to_f32(x[i]);
        volatile tt_l1_ptr float* hi = h + i * 3;
        const volatile tt_l1_ptr float* wi = w + i * 4;
        float acc = hi[0] * wi[0] + hi[1] * wi[1] + hi[2] * wi[2] + xi * wi[3];
        o[i] = silu(acc);
        hi[0] = hi[1];
        hi[1] = hi[2];
        hi[2] = xi;
    }

    noc_async_write(h_l1, h_ag.get_noc_addr(page), H_BYTES);
    noc_async_write(o_l1, get_noc_addr(root_xy & 0xFF, root_xy >> 8, out_root + c * O_BYTES), O_BYTES);
    noc_async_write_barrier();
}
