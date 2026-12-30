// SPDX-License-Identifier: Apache-2.0
// TinyTens flat residual-add + RMSNorm on one core, then broadcast to every matmul core.
//
// CB 0: residual in   CB 1: delta   CB 2: residual out (h + delta)
// CB 3: gamma         CB 4: normalised output (the root core's matmul input, or a temp vector when TT_ROW_SCATTER)
// With TT_ADD the residual is updated first; otherwise CB 0 is normalised directly.
// With TT_ROW_SCATTER the normalised vector is scattered into row `row` of an M-row Tile([M, 32]) buffer
// at `out` on the root core, and broadcast to peers when `do_bcast` is non-zero.

#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_utils.hpp"
#include "models/demos/deepseek_v3_b1/unified_kernels/rmsnorm.hpp"

constexpr uint32_t NT = get_named_compile_time_arg_val("nt");
constexpr bool FP32 = get_named_compile_time_arg_val("fp32") == 1;

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
#if defined(TT_GAMMA_DRAM)
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(0)) + get_common_arg_val<uint32_t>(1),
                   get_common_arg_val<uint32_t>(2), NT * 2048);
    noc_async_read_barrier();
#endif
    unified_kernels::setup_sharded_buffer(0, NT);
#if defined(TT_ADD)
    unified_kernels::setup_sharded_buffer(1, NT);
#endif
    unified_kernels::setup_sharded_buffer(3, NT);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t out = get_common_arg_val<uint32_t>(0);
    const uint32_t table = get_common_arg_val<uint32_t>(1);
    const uint32_t n = get_common_arg_val<uint32_t>(2);
    cb_wait_front(4, NT);
#if defined(TT_ROW_SCATTER)
    const uint32_t tmp = get_common_arg_val<uint32_t>(3);
    const uint32_t M = get_common_arg_val<uint32_t>(4);
    const uint32_t row = get_common_arg_val<uint32_t>(5);
    const uint32_t do_bcast = get_common_arg_val<uint32_t>(6);
    constexpr uint32_t NH = NT * 64;  // H / 16 half-tiles of 32 bytes (8 uint32 words)
    // Use hardware NOC one-packet-with-state self-DMA (bypasses BRISC cache & scalar stalls)
    const uint64_t self_xy = get_noc_addr(my_x[0], my_y[0], 0);
    noc_async_write_one_packet_set_state(self_xy, 32);
    const uint32_t stride = M * 32;
    uint32_t s_addr = tmp;
    uint32_t d_addr = out + row * 32;
    for (uint32_t j = 0; j < NH; j++) {
        noc_async_write_one_packet_with_state(s_addr, d_addr);
        s_addr += 32;
        d_addr += stride;
    }
    noc_async_write_barrier();
    if (do_bcast) {
        const volatile tt_l1_ptr uint32_t* peers = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table);
        const uint32_t nbytes = M * NT * 2048;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t px = peers[i] & 0xFF;
            const uint32_t py = peers[i] >> 8;
            if (i & 1) {
                noc_async_write(out, get_noc_addr(px, py, out, 1), nbytes, 1);
            } else {
                noc_async_write(out, get_noc_addr(px, py, out, 0), nbytes, 0);
            }
        }
        noc_async_write_barrier(0);
        noc_async_write_barrier(1);
    }
#else
    const volatile tt_l1_ptr uint32_t* peers = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table);
    for (uint32_t i = 0; i < n; i++) {
        noc_async_write(out, get_noc_addr(peers[i] & 0xFF, peers[i] >> 8, out), NT * 2048);
    }
    noc_async_write_barrier();
#endif
    cb_pop_front(4, NT);
#elif defined(COMPILE_FOR_TRISC)
    deepseek_compute_kernel_init();
#if defined(TT_ADD)
    constexpr uint32_t X = 2;
    reconfig_full_operand(0, 1);
    pack_reconfig_data_format<true>(2);
    add_init(0, 1);
    cb_wait_front(0, NT);
    cb_wait_front(1, NT);
    cb_reserve_back(2, NT);
    for (uint32_t i = 0; i < NT; i++) {
        tile_regs_acquire();
        add_tiles(0, 1, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 2);
        tile_regs_release();
    }
    cb_push_back(2, NT);
    cb_pop_front(0, NT);
    cb_pop_front(1, NT);
#else
    constexpr uint32_t X = 0;
#endif
    using CT = deepseek_b1_ops::RMSNorm::ComputeCTArgs<FP32, NT, false, X, 3, 4>;
    deepseek_b1_ops::RMSNorm::ComputeArgs args{
        .epsilon = get_common_arg_val<uint32_t>(0),
        .scalar = get_common_arg_val<float>(1),
    };
    deepseek_b1_ops::RMSNorm::Op<CT, true, true> op;
    op(args);
#endif
}
