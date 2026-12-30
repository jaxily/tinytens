// SPDX-License-Identifier: Apache-2.0
// On-device whole-token trace glue running on root core BRISC.
// Default (prep): loads emb[tok] -> fh[0], cos/sin[pos] -> cos_t/sin_t, updates pos_t in DRAM.
// With TT_COMMIT: reads next_tok from DeviceArgmax, appends to out_ids[step], updates state (tok, pos+1, step+1).

#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t H_BYTES = get_named_compile_time_arg_val("h_bytes");
    volatile tt_l1_ptr uint32_t* state = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
#if defined(TT_COMMIT)
    const volatile tt_l1_ptr uint32_t* argmax_out = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(1));
    volatile tt_l1_ptr uint32_t* out_ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(2));
    const uint32_t next_tok = argmax_out[0];
    const uint32_t step = state[2];
    out_ids[step] = next_tok;
    state[0] = next_tok;
    state[1] = state[1] + 1;
    state[2] = step + 1;
#else
    const uint32_t fh0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t emb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cos_tab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t sin_tab_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cos_t_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t sin_t_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t hc_xy = get_common_arg_val<uint32_t>(7);
    const uint32_t pos_t_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t tmp_cs_addr = get_common_arg_val<uint32_t>(9);

    const uint32_t tok = state[0];
    const uint32_t pos = state[1];

    // Write pos to DRAM pos_t tensor (use 16-byte-aligned slot state[4] for DRAM NOC write)
    state[4] = pos;
    InterleavedAddrGen<true> pos_ag{.bank_base_address = pos_t_addr, .page_size = 4};
    noc_async_write(get_common_arg_val<uint32_t>(0) + 16, pos_ag.get_noc_addr(0), 4);

    // Read emb[tok] directly into fh[0]
    InterleavedAddrGen<true> emb_ag{.bank_base_address = emb_addr, .page_size = H_BYTES};
    noc_async_read(emb_ag.get_noc_addr(tok), fh0_addr, H_BYTES);

    // Read cos_tab[pos] and sin_tab[pos] (256 bytes each) into tmp_cs_addr
    InterleavedAddrGen<true> cs_ag_c{.bank_base_address = cos_tab_addr, .page_size = 256};
    InterleavedAddrGen<true> cs_ag_s{.bank_base_address = sin_tab_addr, .page_size = 256};
    noc_async_read(cs_ag_c.get_noc_addr(pos), tmp_cs_addr, 256);
    noc_async_read(cs_ag_s.get_noc_addr(pos), tmp_cs_addr + 256, 256);
    noc_async_read_barrier();

    // Scatter 8 half-tiles (32 bytes each) into tiled cos_t and sin_t on hc
    const uint32_t hx = hc_xy & 0xFF;
    const uint32_t hy = hc_xy >> 8;
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t dst_off = (i >> 1) * 2048 + (i & 1) * 512;
        noc_async_write(tmp_cs_addr + i * 32, get_noc_addr(hx, hy, cos_t_addr + dst_off), 32);
        noc_async_write(tmp_cs_addr + 256 + i * 32, get_noc_addr(hx, hy, sin_t_addr + dst_off), 32);
    }
    noc_async_write_barrier();
#endif
#endif
}
