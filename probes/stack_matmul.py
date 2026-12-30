"""Helpers for running many DRAM-resident compressed matmuls on one Blackhole card.

Weights are packed in the same per-bank, column-major tile order that
CompressedTensor + shuffle_tensor_tiles produce. All matrices of one shape share a
single DRAM buffer per bank, and probes/kernels/stack_matmul_compressed.cpp streams
them one after another.
"""
from __future__ import annotations

import os

import numpy as np
import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreCompileTimeDescriptor, UnifiedKernelDescriptor,
)

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "stack_matmul_compressed.cpp")
TILE_BYTES = np.array([1088, 576, 320, 0], dtype=np.int64)
DATA_FMT = np.array([6, 7, 15, 15], dtype=np.uint32)
_b = ttnn._ttnn.bfp_utils
PACK = {0: _b.pack_bfp8, 1: _b.pack_bfp4, 2: _b.pack_bfp2}


def align(n, a=64):
    return (n + a - 1) // a * a


def dram_used(dev):
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return int(mv.total_bytes_allocated_per_bank) * int(mv.num_banks)


def dram_total(dev):
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return int(mv.total_bytes_per_bank) * int(mv.num_banks)


def bank_order(a2d, banks=8):
    """[banks, per_n * kt] assignment in column-major streaming order."""
    kt, nt = a2d.shape
    return a2d.reshape(kt, banks, nt // banks).transpose(1, 2, 0).reshape(banks, -1)


def pack_matrix(w, a2d, banks=8):
    """Pack a [K, N] matrix into one byte string per DRAM bank."""
    K, N = w.shape
    kt, nt = K // 32, N // 32
    x = np.ascontiguousarray(w.detach().float().numpy())
    tiles = x.reshape(kt, 32, banks, nt // banks, 32).transpose(2, 3, 0, 1, 4).reshape(banks, -1, 1024)
    order = bank_order(a2d, banks)
    out = []
    for b in range(banks):
        f = order[b]
        sizes = TILE_BYTES[f]
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        buf = np.zeros(int(sizes.sum()), np.uint8)
        for fi, fn in PACK.items():
            idx = np.nonzero(f == fi)[0]
            if not idx.size:
                continue
            sz = int(TILE_BYTES[fi])
            packed = np.asarray(fn(np.ascontiguousarray(tiles[b, idx]).ravel(), row_major_input=True)).view(np.uint8)
            packed = packed.reshape(idx.size, sz)
            buf[(offs[idx][:, None] + np.arange(sz)).ravel()] = packed.ravel()
        out.append(buf)
    return out


UNPACK = {0: _b.unpack_bfp8, 1: _b.unpack_bfp4, 2: _b.unpack_bfp2}


def unpack_bank(buf, f, kt):
    """Inverse of one bank of pack_matrix: returns [K, N / banks] float32."""
    f = np.asarray(f)
    sizes = TILE_BYTES[f]
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    tiles = np.zeros((f.size, 1024), np.float32)
    for fi, fn in UNPACK.items():
        idx = np.nonzero(f == fi)[0]
        if not idx.size:
            continue
        sz = int(TILE_BYTES[fi])
        raw = np.ascontiguousarray(np.asarray(buf)[offs[idx][:, None] + np.arange(sz)]).view(np.uint32)
        tiles[idx] = np.asarray(fn(raw.ravel(), row_major_output=True)).reshape(idx.size, 1024)
    per = f.size // kt
    return torch.from_numpy(tiles.reshape(per, kt, 32, 32).transpose(1, 2, 0, 3).reshape(kt * 32, per * 32).copy())


def unpack_matrix(parts, a2d):
    """Inverse of pack_matrix: returns the [K, N] float32 matrix."""
    order = bank_order(a2d, len(parts))
    return torch.cat([unpack_bank(p, order[b], a2d.shape[0]) for b, p in enumerate(parts)], 1)


def dram_buffer(dev, per_bank):
    """Upload a [banks, bytes] uint8 array as a width-sharded DRAM tensor."""
    banks, n = per_bank.shape
    dg = dev.dram_grid_size()
    dgrid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dg.x - 1, dg.y - 1))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(dgrid, [1, n], ttnn.ShardOrientation.ROW_MAJOR))
    t = torch.from_numpy(np.ascontiguousarray(per_bank).reshape(1, banks * n))
    return ttnn.from_torch(t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)


class Geometry:
    def __init__(self, dev, K, N, cpb=4, sbk=32, split=1, fp32=False, fidelity=None):
        self.dev, self.K, self.N, self.cpb, self.sbk, self.split = dev, K, N, cpb, sbk, split
        self.fp32 = fp32
        self.fidelity = fidelity or ttnn.MathFidelity.LoFi
        self.prim = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
        self.banks = len(self.prim)
        self.cores = [ttnn.CoreCoord(c.x + o, c.y) for c in self.prim for o in range(cpb)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.kt = K // 32
        assert self.kt % sbk == 0 and sbk % 2 == 0
        self.nsb = self.kt // sbk
        assert self.nsb % split == 0
        self.per_n = N // 32 // len(self.cores)
        assert self.per_n * 32 * len(self.cores) == N
        self.nit = self.per_n * self.nsb
        self.fmt_off = align(64 + 4 * self.nit)
        self.meta_bytes = align(self.fmt_off + 4 * self.per_n * self.kt)
        tile = ttnn.Tile([1, 32])
        nc = len(self.cores)
        amc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [1, K], ttnn.ShardOrientation.ROW_MAJOR))
        ow = N * split
        omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [1, ow // nc], ttnn.ShardOrientation.ROW_MAJOR))
        self.amc = amc
        self.tile = tile
        self.a = ttnn.from_torch(torch.zeros(nc, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=amc, tile=tile)
        self.o = ttnn.from_torch(torch.zeros(1, ow), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=omc, tile=tile)
        cbw = sbk * 3 * 32
        cmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [32, cbw], ttnn.ShardOrientation.ROW_MAJOR))
        self.cb1 = ttnn.from_torch(torch.zeros(1, 1, 32, cbw * nc), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=cmc, tile=ttnn.Tile([32, 32]))
        smc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [1, self.meta_bytes], ttnn.ShardOrientation.ROW_MAJOR))
        self.scratch = ttnn.from_torch(torch.zeros(nc, self.meta_bytes, dtype=torch.uint8), dtype=ttnn.uint8,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=smc)

    def set_input(self, x):
        host = ttnn.from_torch(x.float().repeat(len(self.cores), 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               memory_config=self.amc, tile=self.tile)
        ttnn.copy_host_to_device_tensor(host, self.a)

    def output(self):
        y = ttnn.to_torch(self.o).float().reshape(self.N // 32, self.split, 32)
        return y.sum(1).reshape(1, self.N)

    def metadata(self, a2d, base_off):
        """Per-bank metadata block for one matrix stored at byte offset base_off in each bank."""
        order = bank_order(a2d, self.banks)
        per = self.per_n * self.kt
        out = np.zeros((self.banks, self.cpb * self.meta_bytes), np.uint8)
        for b in range(self.banks):
            sizes = TILE_BYTES[order[b]]
            start = np.concatenate([[0], np.cumsum(sizes)])
            for c in range(self.cpb):
                f = order[b, c * per:(c + 1) * per]
                s = sizes[c * per:(c + 1) * per].reshape(self.nit, self.sbk)
                blk = np.zeros(self.meta_bytes // 4, np.uint32)
                blk[0] = base_off + int(start[c * per])
                blk[16:16 + self.nit] = s.sum(1)
                rel = (np.cumsum(s, 1) - s) >> 4
                fmt = (rel.astype(np.uint32) << 8) | DATA_FMT[f.reshape(self.nit, self.sbk)]
                o = self.fmt_off // 4
                blk[o:o + per] = fmt.ravel()
                out[b, c * self.meta_bytes:(c + 1) * self.meta_bytes] = blk.view(np.uint8)
        return out

    def program(self, meta, weights, first, count):
        bank_v, vc_v, cib_v, nx_v, ny_v = [], [], [], [], []
        bank_ids = []
        for bi, p in enumerate(self.prim):
            vc = bi & 3
            for j in range(bi):
                if self.prim[j].y == p.y and (bank_ids[j] & 3) == (bi & 3):
                    vc = (vc + 1) & 3
                    break
            bank_ids.append(bi)
            for o in range(self.cpb):
                i = bi * self.cpb + o
                c = self.cores[i]
                nxt = self.cores[bi * self.cpb + (o + 1) % self.cpb]
                nn = self.dev.worker_core_from_logical_core(nxt)
                bank_v.append((c, bi)); vc_v.append((c, vc)); cib_v.append((c, o))
                nx_v.append((c, nn.x)); ny_v.append((c, nn.y))
        common = [("subblock_k", self.sbk), ("per_core_n", self.per_n), ("num_subblocks_k", self.nsb),
                  ("scratch_addr", self.scratch.buffer_address()), ("fmt_off", self.fmt_off), ("split", self.split),
                  ("cb_in1_size_bytes", self.sbk * 3 * 1088)]
        ncrisc = common + [("noc_max_page_size", 16384), ("meta_stride", self.cpb * self.meta_bytes),
                           ("meta_bytes", self.meta_bytes), ("cores_per_bank", self.cpb)]
        trisc = common + [("in1_base_shifted", (self.cb1.buffer_address() >> 4) - 1)]

        def sync_cb(i):
            return ttnn.CBDescriptor(total_size=64, core_ranges=self.grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=64)])
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, self.a), ttnn.cb_descriptor_from_sharded_tensor(1, self.cb1),
               ttnn.cb_descriptor_from_sharded_tensor(2, self.o), sync_cb(3), sync_cb(4)]
        uk = UnifiedKernelDescriptor(
            kernel_source=KERNEL, core_ranges=self.grid,
            ncrisc_named_compile_time_args=ncrisc, brisc_named_compile_time_args=common, trisc_named_compile_time_args=trisc,
            ncrisc_common_runtime_args=[first, count, meta.buffer_address(), weights.buffer_address()],
            brisc_common_runtime_args=[first, count], trisc_common_runtime_args=[first, count],
            trisc_compute_config=ttnn.ComputeConfigDescriptor(math_fidelity=self.fidelity, math_approx_mode=False,
                                                              fp32_dest_acc_en=self.fp32, dst_full_sync_en=False),
            per_core_compile_time_descriptors=[
                PerCoreCompileTimeDescriptor(named_compile_time_arg=n, core_values=v, other_value=0)
                for n, v in (("bank_id", bank_v), ("vc", vc_v), ("core_in_bank_idx", cib_v),
                             ("next_core_noc_x", nx_v), ("next_core_noc_y", ny_v))],
            defines=[("TT_FP32_ACC", "1")] if self.fp32 else [],
        )
        prog = ttnn.ProgramDescriptor(kernels=uk.get_kernel_descriptors().kernels, cbs=cbs,
                                      semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=self.grid, initial_value=0)])
        io = [self.a, weights, self.o, self.cb1, self.scratch, meta]
        return lambda: ttnn.generic_op(io, prog)

    def free(self):
        for t in (self.a, self.o, self.cb1, self.scratch):
            ttnn.deallocate(t)


class Stack:
    """All matrices of one shape, resident in DRAM."""

    def __init__(self, geo, assignments, packed_iter):
        self.geo = geo
        sizes = [align(int(TILE_BYTES[bank_order(a, geo.banks)].sum(1).max())) for a in assignments]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        total = int(sum(sizes))
        buf = np.zeros((geo.banks, total), np.uint8)
        for off, parts in zip(self.offsets, packed_iter):
            for b, p in enumerate(parts):
                buf[b, off:off + p.size] = p
        before = dram_used(geo.dev)
        self.w = dram_buffer(geo.dev, buf)
        del buf
        ttnn.synchronize_device(geo.dev)
        self.weight_bytes = dram_used(geo.dev) - before
        meta = np.concatenate([geo.metadata(a, int(o)) for a, o in zip(assignments, self.offsets)], 1)
        before = dram_used(geo.dev)
        self.m = dram_buffer(geo.dev, meta)
        ttnn.synchronize_device(geo.dev)
        self.meta_bytes = dram_used(geo.dev) - before
        self.n = len(assignments)

    def run(self, first=0, count=None):
        return self.geo.program(self.m, self.w, first, self.n if count is None else count)

    def free(self):
        ttnn.deallocate(self.w)
        ttnn.deallocate(self.m)
