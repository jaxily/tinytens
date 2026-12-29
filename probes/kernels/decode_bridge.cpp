// SPDX-License-Identifier: Apache-2.0
// TinyTens layout bridge between the flat 1x32 buffers of stack_matmul_compressed.cpp
// and ordinary 32x32-tiled L1 tensors used by stock ttnn ops.
//
// Each core walks a host-built table of copies between a local L1 buffer and
// remote L1 shards. Entry: local_off, remote_xy, remote_off, len | (base << 16) | (write << 31).
// With BROADCAST, core 0 first fills its local buffer from the table and the
// other cores then pull that whole buffer in one transfer.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t table = get_common_arg_val<uint32_t>(0);
    const uint32_t local = get_common_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(0);
#ifdef BROADCAST
    const uint32_t root = get_common_arg_val<uint32_t>(2);
    const uint32_t bytes = get_common_arg_val<uint32_t>(3);
    const uint32_t others = get_common_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint64_t root_sem = get_noc_addr(root & 0xFF, root >> 8, get_semaphore(0));
    if (n == 0) {
        noc_semaphore_inc(root_sem, 1);
        noc_semaphore_wait(sem, 1);
        noc_semaphore_set(sem, 0);
        noc_async_read(get_noc_addr(root & 0xFF, root >> 8, local), local, bytes);
        noc_async_read_barrier();
        return;
    }
    constexpr uint32_t first_base = 5;
#else
    constexpr uint32_t first_base = 2;
#endif
    const volatile tt_l1_ptr uint32_t* e = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table);
    for (uint32_t i = 0; i < n; i++, e += 4) {
        const uint32_t xy = e[1];
        const uint32_t meta = e[3];
        const uint32_t len = meta & 0xFFFF;
        const uint32_t base = get_common_arg_val<uint32_t>(first_base + ((meta >> 16) & 0xF));
        const uint64_t remote = get_noc_addr(xy & 0xFF, xy >> 8, base + e[2]);
        const uint32_t here = local + e[0];
        if (meta >> 31) {
            noc_async_write(here, remote, len);
        } else {
            noc_async_read(remote, here, len);
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
#ifdef BROADCAST
    noc_semaphore_wait(sem, others);
    noc_semaphore_set(sem, 0);
    const volatile tt_l1_ptr uint32_t* peers = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table) + 4 * n;
    for (uint32_t i = 0; i < others; i++) {
        noc_semaphore_inc(get_noc_addr(peers[i] & 0xFF, peers[i] >> 8, get_semaphore(0)), 1);
    }
    noc_async_atomic_barrier();
#endif
}
