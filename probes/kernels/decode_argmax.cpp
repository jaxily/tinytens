// SPDX-License-Identifier: Apache-2.0
// Fast 32-core on-device argmax over sharded Tile([M, 32]) lm_head logits in L1.
// Each core holds NCH chunks of PER_H bf16 logits per row (M rows interleaved in 16-element half-tiles).
// Common runtime args:
//   [0] logits_addr  [1] partial_addr (on root)  [2] out_addr (on root)
//   [3] root_xy      [4] n_peers (nc - 1)        [5] V (vocab size)
// Per-core runtime args:
//   [0] core_idx (0..nc-1)

#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"

#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t M = get_named_compile_time_arg_val("M");
constexpr uint32_t NCH = get_named_compile_time_arg_val("nch");
constexpr uint32_t PER_H = get_named_compile_time_arg_val("per_h");
constexpr uint32_t NC = get_named_compile_time_arg_val("nc");
FORCE_INLINE int32_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000) ? -static_cast<int32_t>(u & 0x7FFF) : static_cast<int32_t>(u);
}
#endif

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t partial_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t root_xy = get_common_arg_val<uint32_t>(3);
    const uint32_t n_peers = get_common_arg_val<uint32_t>(4);
    const uint32_t V = get_common_arg_val<uint32_t>(5);
    const uint32_t c = get_arg_val<uint32_t>(0);

    const volatile tt_l1_ptr uint16_t* lg = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(logits_addr);
    volatile tt_l1_ptr uint32_t* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partial_addr);

    int32_t best_v[M];
    uint32_t best_i[M];
    for (uint32_t r = 0; r < M; r++) {
        best_v[r] = -0x7FFFFFFF;
        best_i[r] = 0;
    }

    constexpr uint32_t NH = PER_H / 16;
    constexpr uint32_t CHUNK_STRIDE = M * PER_H;  // uint16 elements per chunk per core
    constexpr uint32_t CHUNK_VOCAB = NC * PER_H;

    for (uint32_t ch = 0; ch < NCH; ch++) {
        const uint32_t base_vocab = ch * CHUNK_VOCAB + c * PER_H;
        if (base_vocab >= V) continue;
        const volatile tt_l1_ptr uint16_t* p_ch = lg + ch * CHUNK_STRIDE;
        for (uint32_t j = 0; j < NH; j++) {
            const uint32_t v0 = base_vocab + j * 16;
            if (v0 >= V) break;
            const uint32_t n_el = (v0 + 16 <= V) ? 16 : (V - v0);
            for (uint32_t r = 0; r < M; r++) {
                const volatile tt_l1_ptr uint16_t* row_p = p_ch + (j * M + r) * 16;
                int32_t bv = best_v[r];
                uint32_t bi = best_i[r];
                for (uint32_t e = 0; e < n_el; e++) {
                    int32_t val = bf16_to_ord(row_p[e]);
                    if (val > bv) {
                        bv = val;
                        bi = v0 + e;
                    }
                }
                best_v[r] = bv;
                best_i[r] = bi;
            }
        }
    }

    // Write local (ord, idx) pairs into partial[c]
    const uint32_t slot_off = c * M * 2;
    for (uint32_t r = 0; r < M; r++) {
        part[slot_off + r * 2 + 0] = static_cast<uint32_t>(best_v[r]);
        part[slot_off + r * 2 + 1] = best_i[r];
    }

    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    if (c != 0) {
        const uint64_t dst = get_noc_addr(root_xy & 0xFF, root_xy >> 8, partial_addr + slot_off * 4);
        noc_async_write(partial_addr + slot_off * 4, dst, M * 8);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_xy & 0xFF, root_xy >> 8, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait(sem, n_peers);
        noc_semaphore_set(sem, 0);
        uint32_t res_ids[M];
        for (uint32_t r = 0; r < M; r++) {
            int32_t bv = -0x7FFFFFFF;
            uint32_t bi = 0;
            for (uint32_t k = 0; k < NC; k++) {
                const uint32_t off = k * M * 2 + r * 2;
                int32_t val = static_cast<int32_t>(part[off + 0]);
                uint32_t idx = part[off + 1];
                if (val > bv || (val == bv && idx < bi)) {
                    bv = val;
                    bi = idx;
                }
            }
            res_ids[r] = bi;
        }
        for (uint32_t r = 0; r < M; r++) part[r] = res_ids[r];
        InterleavedAddrGen<true> out_ag{.bank_base_address = out_addr, .page_size = 64};
        noc_async_write(partial_addr, out_ag.get_noc_addr(0), M * 4);
        noc_async_write_barrier();
    }
#endif
}
