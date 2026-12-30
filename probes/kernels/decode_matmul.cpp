// SPDX-License-Identifier: Apache-2.0
// Fused decode variant of stack_matmul_compressed.cpp.
// BRISC fills the input vector before compute starts (TT_IN) and scatters the
// output to its consumer after compute finishes (TT_OUT), so the separate
// layout-bridge launches disappear.
//
// Table layout per core (uint32 words):
//   [0] n_in  [1] n_out  [2] in_mode (0 none, 1 gather, 2 root, 3 peer,
//       4 split root, 5 split helper)  [3] peer_off
//   Split modes share the gather: each core fills its own slice of the input and
//   sends it to the root, which then releases the assembled vector to every core.
//   then n_in + n_out entries of (local_off, xy, remote_off, len | base << 16 | bank << 31)
//   then the peer list for the root.
// TinyTens multi-layer variant of tt-metal's DRAMStreamingMatmulCompressed kernel.
//
// The streaming and compute loops are the same as the stock kernel. The changes are:
//   * one launch walks over many weight matrices of the same shape;
//   * each matrix's metadata (DRAM offset, subblock sizes, per-tile formats) is fetched
//     from DRAM into a small L1 scratch area, so the whole model can stay resident;
//   * optional fp32 destination accumulation and optional split-K partial outputs.
//
// By default every core sharing a DRAM bank streams independently. TT_RING restores
// the stock round-robin semaphore handoff, which stalls low-bit mixed layouts.
// Per-core bank placement is a runtime argument, so each geometry compiles once.

#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_utils.hpp"
#include "models/demos/deepseek_v3_b1/unified_kernels/dram_streaming_matmul_compressed.hpp"

namespace {
constexpr uint32_t cb_in0 = 0;
constexpr uint32_t cb_in1 = 1;
constexpr uint32_t cb_out = 2;
constexpr uint32_t cb_ready = 3;
constexpr uint32_t cb_done = 4;
constexpr uint32_t subblock_k = get_named_compile_time_arg_val("subblock_k");
constexpr uint32_t per_core_n = get_named_compile_time_arg_val("per_core_n");
constexpr uint32_t num_subblocks_k = get_named_compile_time_arg_val("num_subblocks_k");
constexpr uint32_t num_tiles_k = subblock_k * num_subblocks_k;
constexpr uint32_t fmt_off = get_named_compile_time_arg_val("fmt_off");
constexpr uint32_t split = get_named_compile_time_arg_val("split");
constexpr uint32_t out_tiles = per_core_n * split;
constexpr uint32_t cb_in1_size_bytes = get_named_compile_time_arg_val("cb_in1_size_bytes");
}  // namespace

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE uint64_t remote_of(const volatile tt_l1_ptr uint32_t* e) {
    const uint32_t meta = e[3];
    const uint32_t base = get_common_arg_val<uint32_t>(8 + ((meta >> 16) & 0xF));
    const uint32_t xy = e[1];
    if (meta >> 31) {
        InterleavedAddrGen<false> ag{.bank_base_address = base, .page_size = 2048};
        return ag.get_noc_addr(xy, e[2]);
    }
    return get_noc_addr(xy & 0xFF, xy >> 8, base + e[2]);
}
#endif

void kernel_main() {
    const uint32_t first = get_common_arg_val<uint32_t>(0);
    const uint32_t count = get_common_arg_val<uint32_t>(1);

#if defined(COMPILE_FOR_NCRISC)
    const uint32_t scratch = get_common_arg_val<uint32_t>(4);
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    constexpr uint32_t max_page_size = get_named_compile_time_arg_val("noc_max_page_size");
    const uint32_t core_in_bank_idx = get_arg_val<uint32_t>(2);
    constexpr uint32_t meta_stride = get_named_compile_time_arg_val("meta_stride");
    constexpr uint32_t meta_bytes = get_named_compile_time_arg_val("meta_bytes");
    constexpr uint32_t cores_per_bank = get_named_compile_time_arg_val("cores_per_bank");
    constexpr uint32_t num_iterations = num_subblocks_k * per_core_n;
    constexpr uint32_t num_buffers = 3;
    constexpr uint32_t extra_blocks_in_flight = 1;
    constexpr uint32_t max_subblock_bytes = cb_in1_size_bytes / num_buffers;

    const uint32_t meta_base = get_common_arg_val<uint32_t>(2);
    const uint32_t weight_base = get_common_arg_val<uint32_t>(3);

#if !defined(TT_IN)
    unified_kernels::setup_sharded_buffer(cb_in0, num_tiles_k);
#endif

#if defined(TT_RING)
    const uint32_t next_x = get_arg_val<uint32_t>(3);
    const uint32_t next_y = get_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    uint64_t next_sem_noc_addr = get_noc_addr(next_x, next_y, 0) | (uint64_t)get_semaphore(0);
#endif
    uint64_t in1_base_addr = get_noc_addr_from_bank_id<true>(bank_id, weight_base);
    uint64_t meta_addr = get_noc_addr_from_bank_id<true>(bank_id, meta_base);
    const volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch);
    const volatile tt_l1_ptr uint32_t* meta_ptr = hdr + 16;

    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const uint32_t cb_in1_base = get_write_ptr(cb_in1);

    for (uint32_t m = 0; m < count; m++) {
        uint32_t idx = first + m;
        uint64_t src = meta_addr + (uint64_t)idx * meta_stride + core_in_bank_idx * meta_bytes;
        noc_async_read(src, scratch, meta_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(cb_ready, 1);
        cb_push_back(cb_ready, 1);

        uint32_t dram_read_offset = hdr[0];
        noc_async_read_one_packet_set_state<true>(in1_base_addr, max_page_size, vc);
        uint32_t programmed_size = max_page_size;

        uint32_t num_free_blocks_in_buffer = num_buffers;
        uint32_t curr_block_trid = 1;
        uint32_t block_trid_to_wait = 1;
        cb_reserve_back(cb_in1, subblock_k * (extra_blocks_in_flight + 1));
        uint32_t l1_write_addr_in1 = get_write_ptr(cb_in1);
        uint32_t cb_in1_end = cb_in1_base + cb_in1_size_bytes;

#if defined(TT_RING)
        if (core_in_bank_idx > 0) {
            noc_semaphore_wait(sem_ptr, 1);
            noc_semaphore_set(sem_ptr, 0);
        }
#endif

        uint32_t iter = 0;
        while (iter < num_iterations) {
            uint32_t batch_size = std::min(num_buffers, num_iterations - iter);
            for (uint32_t b = 0; b < batch_size; b++) {
                uint32_t block_size = meta_ptr[iter];
                uint32_t slot_start = l1_write_addr_in1;
                noc_async_read_set_trid(curr_block_trid);
                uint32_t remaining = block_size;
                while (remaining > 0) {
                    uint32_t chunk = (remaining > max_page_size) ? max_page_size : remaining;
                    if (chunk != programmed_size) {
                        noc_async_read_one_packet_set_state<true>(in1_base_addr, chunk, vc);
                        programmed_size = chunk;
                    }
                    noc_async_read_one_packet_with_state_with_trid(
                        in1_base_addr, dram_read_offset, l1_write_addr_in1, curr_block_trid);
                    dram_read_offset += chunk;
                    l1_write_addr_in1 += chunk;
                    remaining -= chunk;
                }
                l1_write_addr_in1 = slot_start + max_subblock_bytes;
#if defined(TT_RING)
                if (b == batch_size - 1) {
                    noc_semaphore_inc(next_sem_noc_addr, 1);
                }
#endif
                if (num_free_blocks_in_buffer == num_buffers - extra_blocks_in_flight) {
                    noc_async_read_barrier_with_trid(block_trid_to_wait);
                    cb_push_back(cb_in1, subblock_k);
                    block_trid_to_wait = block_trid_to_wait == num_buffers ? 1 : (block_trid_to_wait + 1);
                    cb_reserve_back(cb_in1, subblock_k * (extra_blocks_in_flight + 1));
                } else {
                    num_free_blocks_in_buffer -= 1;
                }
                curr_block_trid = (curr_block_trid == num_buffers) ? 1 : (curr_block_trid + 1);
                if (l1_write_addr_in1 >= cb_in1_end) {
                    l1_write_addr_in1 = cb_in1_base;
                }
                iter++;
            }
#if defined(TT_RING)
            if (iter < num_iterations) {
                noc_semaphore_wait(sem_ptr, 1);
                noc_semaphore_set(sem_ptr, 0);
            }
#endif
        }
        for (uint32_t i = 0; i < extra_blocks_in_flight; ++i) {
            noc_async_read_barrier_with_trid(block_trid_to_wait);
            cb_push_back(cb_in1, subblock_k);
            block_trid_to_wait = block_trid_to_wait == num_buffers ? 1 : (block_trid_to_wait + 1);
        }
#if defined(TT_RING)
        noc_async_atomic_barrier();
        // The last core of each bank hands the token back to core 0; consume it.
        if (core_in_bank_idx == 0) {
            noc_semaphore_wait(sem_ptr, 1);
            noc_semaphore_set(sem_ptr, 0);
        }
#endif
        (void)cores_per_bank;

        cb_wait_front(cb_done, 1);
        cb_pop_front(cb_done, 1);
        if (m + 1 < count) {
            cb_wait_front(cb_out, out_tiles);
            cb_pop_front(cb_out, out_tiles);
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t table = get_common_arg_val<uint32_t>(2);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t root = get_common_arg_val<uint32_t>(5);
    const uint32_t in_bytes = get_common_arg_val<uint32_t>(6);
    const uint32_t others = get_common_arg_val<uint32_t>(7);
    const volatile tt_l1_ptr uint32_t* t = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table);
    const uint32_t n_in = t[0];
    const uint32_t n_out = t[1];
    const uint32_t mode = t[2];
#if defined(TT_IN)
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    if (mode >= 4) {
        const volatile tt_l1_ptr uint32_t* e = t + 4;
        for (uint32_t i = 0; i < n_in; i++, e += 4) {
            noc_async_read(remote_of(e), in_addr + e[0], e[3] & 0xFFFF);
        }
        noc_async_read_barrier();
        if (mode == 5) {
            const uint32_t lo = t[4];
            const volatile tt_l1_ptr uint32_t* last = t + 4 * n_in;
            const uint32_t hi = last[0] + (last[3] & 0xFFFF);
            noc_async_write(in_addr + lo, get_noc_addr(root & 0xFF, root >> 8, in_addr + lo), hi - lo);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(root & 0xFF, root >> 8, get_semaphore(1)), 1);
            noc_semaphore_wait(sem, 1);
            noc_semaphore_set(sem, 0);
            noc_async_read(get_noc_addr(root & 0xFF, root >> 8, in_addr), in_addr, in_bytes);
            noc_async_read_barrier();
        } else {
            noc_semaphore_wait(sem, others);
            noc_semaphore_set(sem, 0);
            const volatile tt_l1_ptr uint32_t* peers = t + t[3];
            for (uint32_t i = 0; i < others; i++) {
                noc_semaphore_inc(get_noc_addr(peers[i] & 0xFF, peers[i] >> 8, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
        }
    } else if (mode == 3) {
        noc_semaphore_inc(get_noc_addr(root & 0xFF, root >> 8, get_semaphore(1)), 1);
        noc_semaphore_wait(sem, 1);
        noc_semaphore_set(sem, 0);
        noc_async_read(get_noc_addr(root & 0xFF, root >> 8, in_addr), in_addr, in_bytes);
        noc_async_read_barrier();
    } else if (mode != 0) {
        const volatile tt_l1_ptr uint32_t* e = t + 4;
        for (uint32_t i = 0; i < n_in; i++, e += 4) {
            noc_async_read(remote_of(e), in_addr + e[0], e[3] & 0xFFFF);
        }
        noc_async_read_barrier();
        if (mode == 2) {
            noc_semaphore_wait(sem, others);
            noc_semaphore_set(sem, 0);
            const volatile tt_l1_ptr uint32_t* peers = t + t[3];
            for (uint32_t i = 0; i < others; i++) {
                noc_semaphore_inc(get_noc_addr(peers[i] & 0xFF, peers[i] >> 8, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
        }
    }
    unified_kernels::setup_sharded_buffer(cb_in0, num_tiles_k);
#endif
#if defined(TT_OUT)
    cb_wait_front(cb_out, out_tiles);
    const volatile tt_l1_ptr uint32_t* e = t + 4 + 4 * n_in;
    for (uint32_t i = 0; i < n_out; i++, e += 4) {
        noc_async_write(out_addr + e[0], remote_of(e), e[3] & 0xFFFF);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, out_tiles);
#endif

#elif defined(COMPILE_FOR_TRISC)
#if defined(TT_FP32_ACC)
    MATH(ckernel::t6_semaphore_init(ckernel::semaphore::FPU_SFPU, 0, 1));
    PACK(ckernel::t6_semaphore_init(ckernel::SFPU_FPU, 0, 1));
    deepseek_compute_kernel_hw_startup<true>(0, 0, 0);
    MATH((llk_math_reconfig_remap(true)));
#else
    deepseek_compute_kernel_init();
#endif
    constexpr auto dest_layout = CustomMmDestLayout::DefaultSplitAcc;
    reconfig_full_operand<SrcOrder::Reverse>(cb_in0, cb_in1);
    pack_reconfig_data_format<true>(cb_out);
    compressed::custom_mm_compressed_block_init_short<true, 1, dest_layout>(cb_in0, cb_in1, cb_out);
    cb_wait_front(cb_in0, num_tiles_k);

    uint32_t addr_in0 = 0;
    uint32_t in0_face_r_dim = 0;
    uint32_t in0_tile_size = 0;
    UNPACK(({
        uint32_t in0_id = get_operand_id(cb_in0);
        addr_in0 = get_local_cb_interface(in0_id).fifo_rd_ptr - 1;
        in0_face_r_dim = get_operand_face_r_dim(in0_id);
        in0_tile_size = get_local_cb_interface(in0_id).fifo_page_size;
    }));

    constexpr uint32_t per_split = num_subblocks_k / split;
    const uint32_t scratch = get_common_arg_val<uint32_t>(2);
    const uint32_t in1_base = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t slot_size = (cb_in1_size_bytes / 3) >> 4;
    constexpr uint32_t zero_addr = 812;
    uint32_t slot = 0;
    for (uint32_t m = 0; m < count; m++) {
        cb_wait_front(cb_ready, 1);
        cb_pop_front(cb_ready, 1);
        uint32_t fmt_addr = scratch + fmt_off;
        for (uint32_t n = 0; n < per_core_n; n++) {
            uint32_t addr_in0_subblock = addr_in0;
            for (uint32_t s = 0; s < split; s++) {
                cb_reserve_back(cb_out, 1);
                tile_regs_acquire();
                for (uint32_t sb_k = 0; sb_k < per_split; sb_k++) {
                    cb_wait_front(cb_in1, subblock_k);
                    uint32_t slot_base = in1_base + slot * slot_size;
                    if (sb_k < per_split - 1) {
                        compressed::custom_mm_compressed_block_runtime_dram<subblock_k, 1, false, dest_layout>(
                            fmt_addr, addr_in0_subblock, slot_base, zero_addr, in0_face_r_dim, 0);
                    } else {
                        compressed::custom_mm_compressed_block_runtime_dram<subblock_k, 1, true, dest_layout>(
                            fmt_addr, addr_in0_subblock, slot_base, zero_addr, in0_face_r_dim, 0);
                    }
                    slot = slot == 2 ? 0 : slot + 1;
                    addr_in0_subblock += subblock_k * in0_tile_size;
                    fmt_addr += subblock_k * 4;
                    cb_pop_front(cb_in1, subblock_k);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out, 0);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
        }
        cb_reserve_back(cb_done, 1);
        cb_push_back(cb_done, 1);
    }
    custom_mm_block_uninit<dest_layout>(cb_out);
    cb_pop_front(cb_in0, num_tiles_k);
#endif
}
