// SPDX-License-Identifier: Apache-2.0
// Qwen3.8-27B Gated Attention output untilize: TILE [1,4,32,256] bf16 (batch = KV head,
// row = h % 6; already multiplied by sigmoid(gate) on the FPU) -> row-major bf16 o_root
// (24 heads * 256). 4 cores, core b writes heads 6b..6b+5.
// Common runtime args:
//   0 gated_tile_dram
//   1 o_root        (L1 on root, 6144 bf16)
//   2 scr_l1        (local L1 per core, >= 16384 + 3072 B)
//   3 root_xy
// Per-core runtime args: 0 kv group b

#include "api/dataflow/dataflow_api.h"

static inline uint32_t tile_off(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 512 + (r & 15) * 32 + (c & 15) * 2;
}

void kernel_main() {
    const uint32_t o_tile = get_common_arg_val<uint32_t>(0);
    const uint32_t o_root = get_common_arg_val<uint32_t>(1);
    const uint32_t scr_l1 = get_common_arg_val<uint32_t>(2);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(3);
    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t rx = root_xy & 0xFF;
    const uint32_t ry = root_xy >> 8;

    const uint32_t ot_l1 = scr_l1;
    const uint32_t out_l1 = scr_l1 + 16384;
    InterleavedAddrGen<true> o_ag{.bank_base_address = o_tile, .page_size = 2048};
    for (uint32_t tc = 0; tc < 8; tc++) {
        noc_async_read(o_ag.get_noc_addr(b * 8 + tc), ot_l1 + tc * 2048, 2048);
    }
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint16_t* ot = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ot_l1);
    volatile tt_l1_ptr uint16_t* ob = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    for (uint32_t r = 0; r < 6; r++) {
        for (uint32_t d = 0; d < 256; d++) {
            ob[r * 256 + d] = ot[(tile_off(r, d & 31) >> 1) + (d >> 5) * 1024];
        }
    }
    noc_async_write(out_l1, get_noc_addr(rx, ry, o_root + b * 6 * 512), 6 * 512);
    noc_async_write_barrier();
}
