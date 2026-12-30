"""Fused decode helpers: compressed matmuls that gather their input and scatter their output."""
from __future__ import annotations

import os

import numpy as np
import torch

import ttnn
import stack_matmul as S
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import UnifiedKernelDescriptor

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "decode_matmul.cpp")


def shard_cfg(cores, shape, layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


class Fused:
    """One table of input gathers and output scatters attached to a Geometry.

    Entries are (local_off, core_or_page, remote_off, nbytes, base). An int
    core_or_page addresses that tile page of an interleaved L1 tensor.
    """

    def __init__(self, geo, ins=None, outs=None, broadcast=False, split_gather=False):
        self.geo = geo
        nc = len(geo.cores)
        self.has_in, self.has_out = ins is not None, outs is not None
        ins = ins or [[] for _ in range(nc)]
        outs = outs or [[] for _ in range(nc)]

        def xy(core):
            pc = geo.dev.worker_core_from_logical_core(core)
            return pc.x | (pc.y << 8)
        self.root = xy(geo.cores[0])
        rows = []
        for i in range(nc):
            mode = 0
            ein = ins[i]
            if self.has_in:
                if split_gather:
                    mode = 4 if i == 0 else 5
                elif broadcast:
                    mode = 2 if i == 0 else 3
                    if i:
                        ein = []
                else:
                    mode = 1
            w = [len(ein), len(outs[i]), mode, 4 + 4 * (len(ein) + len(outs[i]))]
            for lo, core, ro, ln, b in list(ein) + list(outs[i]):
                if isinstance(core, int):
                    w += [lo, core, ro, ln | (b << 16) | (1 << 31)]
                else:
                    w += [lo, xy(core), ro, ln | (b << 16)]
            if mode in (2, 4):
                w += [xy(c) for c in geo.cores[1:]]
            rows.append(w)
        n = S.align(max(len(r) for r in rows), 16)
        tab = np.zeros((nc, n), np.uint32)
        for i, r in enumerate(rows):
            tab[i, :len(r)] = r
        cfg = shard_cfg(geo.cores, [1, n], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.tab = ttnn.from_torch(torch.from_numpy(tab.view(np.int32)), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=geo.dev, memory_config=cfg)
        self.cache = {}
        self._build()

    def _build(self):
        g = self.geo
        self.ra = ttnn.RuntimeArgs()
        bank_ids = []
        for bi, p in enumerate(g.prim):
            vc = bi & 3
            for j in range(bi):
                if g.prim[j].y == p.y and (bank_ids[j] & 3) == (bi & 3):
                    vc = (vc + 1) & 3
                    break
            bank_ids.append(bi)
            for o in range(g.cpb):
                c = g.cores[bi * g.cpb + o]
                nn = g.dev.worker_core_from_logical_core(g.cores[bi * g.cpb + (o + 1) % g.cpb])
                self.ra[c.x][c.y] = [bi, vc, o, nn.x, nn.y]
        common = [("subblock_k", g.sbk), ("per_core_n", g.per_n), ("num_subblocks_k", g.nsb),
                  ("fmt_off", g.fmt_off), ("split", g.split),
                  ("cb_in1_size_bytes", g.sbk * 3 * 1088)]
        ncrisc = common + [("noc_max_page_size", 16384), ("meta_stride", g.cpb * g.meta_bytes),
                           ("meta_bytes", g.meta_bytes), ("cores_per_bank", g.cpb)]

        def sync_cb(i):
            return ttnn.CBDescriptor(total_size=64, core_ranges=g.grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=64)])
        self.cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, g.a), ttnn.cb_descriptor_from_sharded_tensor(1, g.cb1),
                    ttnn.cb_descriptor_from_sharded_tensor(2, g.o), sync_cb(3), sync_cb(4)]
        defines = [("TT_FP32_ACC", "1")] if g.fp32 else []
        if getattr(g, "ring", False):
            defines.append(("TT_RING", "1"))
        if self.has_in:
            defines.append(("TT_IN", "1"))
        if self.has_out:
            defines.append(("TT_OUT", "1"))
        uk = UnifiedKernelDescriptor(
            kernel_source=KERNEL, core_ranges=g.grid,
            ncrisc_named_compile_time_args=ncrisc, brisc_named_compile_time_args=common, trisc_named_compile_time_args=common,
            ncrisc_common_runtime_args=[0, 1, 0, 0], brisc_common_runtime_args=[0, 1], trisc_common_runtime_args=[0, 1],
            trisc_compute_config=ttnn.ComputeConfigDescriptor(math_fidelity=g.fidelity, math_approx_mode=False,
                                                              fp32_dest_acc_en=g.fp32, dst_full_sync_en=False),
            defines=defines,
        )
        self.kernels = uk.get_kernel_descriptors().kernels
        self.sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=g.grid, initial_value=0) for i in (0, 1)]

    def __call__(self, st, i, *remotes):
        g = self.geo
        key = (st.w.buffer_address(), i) + tuple(r.buffer_address() for r in remotes)
        prog = self.cache.get(key)
        if prog is None:
            ks = []
            sa = g.scratch.buffer_address()
            for kd in self.kernels:
                cfg = kd.config
                rt = kd.runtime_args
                if isinstance(cfg, ttnn.ComputeConfigDescriptor):
                    args = [i, 1, sa, (g.cb1.buffer_address() >> 4) - 1]
                elif cfg.processor == ttnn.DataMovementProcessor.RISCV_1:
                    args = [i, 1, st.m.buffer_address(), st.w.buffer_address(), sa]
                    rt = self.ra
                else:
                    args = [i, 1, self.tab.buffer_address(), g.a.buffer_address(), g.o.buffer_address(),
                            self.root, getattr(g, "M", 1) * g.K * 2, len(g.cores) - 1, *key[2:]]
                ks.append(ttnn.KernelDescriptor(kernel_source=kd.kernel_source, source_type=kd.source_type,
                                                core_ranges=kd.core_ranges, compile_time_args=kd.compile_time_args,
                                                named_compile_time_args=kd.named_compile_time_args, defines=kd.defines,
                                                common_runtime_args=args, runtime_args=rt, config=cfg))
            prog = self.cache[key] = ttnn.ProgramDescriptor(kernels=ks, cbs=self.cbs, semaphores=self.sems)
        ttnn.generic_op([g.a, st.w, g.o, g.cb1, g.scratch, st.m, self.tab, *remotes], prog)

NORM_KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "decode_norm.cpp")


def flat_vec(dev, core, v):
    H = v.numel()
    cfg = shard_cfg([core], [1, H], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    return ttnn.from_torch(v.reshape(1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=cfg, tile=ttnn.Tile([1, 32]))


def flat_cb(i, t, nt):
    d = ttnn.cb_descriptor_from_sharded_tensor(i, t)
    d.total_size = nt * 2048
    d.format_descriptors[0].tile = ttnn.TileDescriptor(ttnn.Tile([32, 32]))
    d.format_descriptors[0].page_size = 2048
    return d


class FlatNorm:
    """Residual add + RMSNorm on the root matmul core, broadcast into every core's input."""

    def __init__(self, geo, eps, fp32=True, fidelity=None):
        import math
        from models.demos.deepseek_v3_b1.utils import float_to_uint32
        self.geo, self.dev = geo, geo.dev
        self.core = geo.cores[0]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        H = geo.K
        assert H % 1024 == 0
        self.nt = H // 1024
        self.fp32 = fp32
        self.fidelity = fidelity or ttnn.MathFidelity.HiFi4
        peers = []
        for c in geo.cores[1:]:
            pc = self.dev.worker_core_from_logical_core(c)
            peers.append(pc.x | (pc.y << 8))
        tab = np.zeros((1, S.align(len(peers), 16)), np.uint32)
        tab[0, :len(peers)] = peers
        cfg = shard_cfg([self.core], [1, tab.shape[1]], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.tab = ttnn.from_torch(torch.from_numpy(tab.view(np.int32)), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=cfg)
        self.n = len(peers)
        self.targs = [float_to_uint32(eps), float_to_uint32(1.0 / math.sqrt(H))]
        self.M = getattr(geo, "M", 1)
        self.tmp = self.vec() if self.M > 1 else None
        self.cache = {}

    def vec(self, v=None):
        return flat_vec(self.dev, self.core, torch.zeros(self.geo.K) if v is None else v)

    def dram_gammas(self, vs):
        """Keep many RMSNorm weights in DRAM; the kernel fetches the one it needs."""
        H = self.geo.K
        raw = torch.stack([v.reshape(H).to(torch.bfloat16) for v in vs]).view(torch.int16).numpy().view(np.uint8).reshape(-1)
        buf = np.zeros((8, raw.size), np.uint8)
        buf[0] = raw
        self.gtab = S.dram_buffer(self.dev, buf)
        self.gstage = self.vec()
        return [("dram", i * H * 2) for i in range(len(vs))]

    def __call__(self, h, gamma, delta=None, h2=None, row=None, bcast=True):
        goff = None
        if isinstance(gamma, tuple):
            goff, gamma = gamma[1], self.gstage
        key = tuple(t.buffer_address() for t in (h, gamma, delta, h2) if t is not None) + (goff, row, bcast)
        prog = self.cache.get(key)
        if prog is None:
            nt = self.nt
            cb4_t = self.tmp if row is not None else self.geo.a
            cbs = [flat_cb(0, h, nt), flat_cb(3, gamma, nt), flat_cb(4, cb4_t, nt)]
            defines = []
            if delta is not None:
                cbs += [flat_cb(1, delta, nt), flat_cb(2, h2, nt)]
                defines = [("TT_ADD", "1")]
            cbs[2].core_ranges = self.grid
            ncr = []
            if goff is not None:
                defines = defines + [("TT_GAMMA_DRAM", "1")]
                ncr = [self.gtab.buffer_address(), goff, gamma.buffer_address()]
            bargs = [self.geo.a.buffer_address(), self.tab.buffer_address(), self.n]
            if row is not None:
                defines = defines + [("TT_ROW_SCATTER", "1")]
                bargs += [self.tmp.buffer_address(), self.M, row, int(bcast)]
            ct = [("nt", nt), ("fp32", int(self.fp32))]
            uk = UnifiedKernelDescriptor(
                ncrisc_common_runtime_args=ncr,
                kernel_source=NORM_KERNEL, core_ranges=self.grid,
                ncrisc_named_compile_time_args=ct, brisc_named_compile_time_args=ct, trisc_named_compile_time_args=ct,
                brisc_common_runtime_args=bargs,
                trisc_common_runtime_args=self.targs,
                trisc_compute_config=ttnn.ComputeConfigDescriptor(math_fidelity=self.fidelity, math_approx_mode=False,
                                                                  fp32_dest_acc_en=self.fp32, dst_full_sync_en=self.fp32),
                defines=defines)
            prog = self.cache[key] = ttnn.ProgramDescriptor(kernels=uk.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
        io = [h, gamma, self.tab] + ([delta, h2] if delta is not None else []) + [self.geo.a]
        if row is not None:
            io.append(self.tmp)
        if goff is not None:
            io.append(self.gtab)
        ttnn.generic_op(io, prog)


ARGMAX_KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "decode_argmax.cpp")
STEP_KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "decode_step.cpp")


class DeviceArgmax:
    """32-core BRISC argmax over sharded Tile([M, 32]) lm_head logits -> M uint32 token IDs on root."""

    def __init__(self, geo, nch, per_h, vocab):
        self.geo, self.dev = geo, geo.dev
        self.M = getattr(geo, "M", 1)
        self.nch, self.per_h, self.vocab = nch, per_h, vocab
        self.nc = len(geo.cores)
        pc = self.dev.worker_core_from_logical_core(geo.cores[0])
        self.root_xy = pc.x | (pc.y << 8)
        # Reuse geo.scratch in L1 for partial and put tiny output tensor in DRAM -> 0 bytes new L1!
        self.partial = getattr(geo, "scratch", None)
        if self.partial is None:
            p_words = S.align(self.nc * self.M * 2, 16)
            pmc = shard_cfg(geo.cores, [1, p_words], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
            self.partial = ttnn.from_torch(torch.zeros(self.nc, p_words, dtype=torch.int32), dtype=ttnn.uint32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=pmc)
        o_words = 16
        self.out = ttnn.from_torch(torch.zeros(1, o_words, dtype=torch.int32), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.out_h = ttnn.from_torch(torch.zeros(1, o_words, dtype=torch.int32), dtype=ttnn.uint32,
                                     layout=ttnn.ROW_MAJOR_LAYOUT)
        self.ra = ttnn.RuntimeArgs()
        for i, c in enumerate(geo.cores):
            self.ra[c.x][c.y] = [i]
        self.cache = {}

    def __call__(self, logits_t):
        key = logits_t.buffer_address()
        prog = self.cache.get(key)
        if prog is None:
            ct = [("M", self.M), ("nch", self.nch), ("per_h", self.per_h), ("nc", self.nc)]
            uk = UnifiedKernelDescriptor(
                kernel_source=ARGMAX_KERNEL, core_ranges=self.geo.grid,
                brisc_named_compile_time_args=ct,
                brisc_common_runtime_args=[
                    logits_t.buffer_address(), self.partial.buffer_address(), self.out.buffer_address(),
                    self.root_xy, self.nc - 1, self.vocab,
                ],
            )
            ks = []
            for kd in uk.get_kernel_descriptors().kernels:
                rt = self.ra if (not isinstance(kd.config, ttnn.ComputeConfigDescriptor) and
                                 kd.config.processor == ttnn.DataMovementProcessor.RISCV_0) else kd.runtime_args
                ks.append(ttnn.KernelDescriptor(
                    kernel_source=kd.kernel_source, source_type=kd.source_type, core_ranges=kd.core_ranges,
                    compile_time_args=kd.compile_time_args, named_compile_time_args=kd.named_compile_time_args,
                    defines=kd.defines, common_runtime_args=kd.common_runtime_args, runtime_args=rt, config=kd.config))
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.geo.grid, initial_value=0)]
            prog = self.cache[key] = ttnn.ProgramDescriptor(kernels=ks, cbs=[], semaphores=sems)
        ttnn.generic_op([logits_t, self.partial, self.out], prog)

    def read_ids(self):
        ttnn.copy_device_to_host_tensor(self.out, self.out_h)
        return [int(x) for x in ttnn.to_torch(self.out_h).reshape(-1)[:self.M].tolist()]


class WholeTokenStepper:
    """On-device prep (emb + RoPE + pos_t) and commit (argmax -> out_ids + state++) for zero-host-sync traces."""

    def __init__(self, geo, emb_cpu, cos_cpu, sin_cpu, fh0, cos_t, sin_t, hc, pos_t, d_argmax, max_tokens=256):
        self.geo, self.dev = geo, geo.dev
        self.fh0, self.cos_t, self.sin_t, self.pos_t, self.d_argmax = fh0, cos_t, sin_t, pos_t, d_argmax
        root = geo.cores[0]
        self.root_grid = ttnn.CoreRangeSet([ttnn.CoreRange(root, root)])
        self.h_bytes = int(emb_cpu.shape[1]) * 2
        self.emb_dram = ttnn.from_torch(emb_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.cos_dram = ttnn.from_torch(cos_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.sin_dram = ttnn.from_torch(sin_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rmc = shard_cfg([root], [1, 16], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.state = ttnn.from_torch(torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.uint32,
                                     layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=rmc)
        self.state_h = ttnn.from_torch(torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.uint32,
                                       layout=ttnn.ROW_MAJOR_LAYOUT)
        ow = S.align(max_tokens, 16)
        omc = shard_cfg([root], [1, ow], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.out_ids = ttnn.from_torch(torch.zeros(1, ow, dtype=torch.int32), dtype=ttnn.uint32,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=omc)
        self.out_ids_h = ttnn.from_torch(torch.zeros(1, ow, dtype=torch.int32), dtype=ttnn.uint32,
                                         layout=ttnn.ROW_MAJOR_LAYOUT)
        tmc = shard_cfg([root], [1, 256], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.tmp_cs = ttnn.from_torch(torch.zeros(1, 256, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=tmc)
        pc = self.dev.worker_core_from_logical_core(hc)
        self.hc_xy = pc.x | (pc.y << 8)
        ct = [("h_bytes", self.h_bytes)]
        uk_p = UnifiedKernelDescriptor(
            kernel_source=STEP_KERNEL, core_ranges=self.root_grid,
            brisc_named_compile_time_args=ct,
            brisc_common_runtime_args=[
                self.state.buffer_address(), fh0.buffer_address(), self.emb_dram.buffer_address(),
                self.cos_dram.buffer_address(), self.sin_dram.buffer_address(),
                cos_t.buffer_address(), sin_t.buffer_address(), self.hc_xy,
                pos_t.buffer_address(), self.tmp_cs.buffer_address(),
            ],
        )
        self.prep_prog = ttnn.ProgramDescriptor(kernels=uk_p.get_kernel_descriptors().kernels, cbs=[], semaphores=[])
        uk_c = UnifiedKernelDescriptor(
            kernel_source=STEP_KERNEL, core_ranges=self.root_grid,
            defines=[("TT_COMMIT", "1")],
            brisc_named_compile_time_args=ct,
            brisc_common_runtime_args=[
                self.state.buffer_address(), d_argmax.partial.buffer_address(), self.out_ids.buffer_address(),
            ],
        )
        self.commit_prog = ttnn.ProgramDescriptor(kernels=uk_c.get_kernel_descriptors().kernels, cbs=[], semaphores=[])

    def set_state(self, tok, pos, step=0):
        t = torch.zeros(1, 16, dtype=torch.int32)
        t[0, 0], t[0, 1], t[0, 2] = int(tok), int(pos), int(step)
        self.state_h = ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(self.state_h, self.state)

    def prep(self):
        ttnn.generic_op([self.state, self.fh0, self.emb_dram, self.cos_dram, self.sin_dram,
                         self.cos_t, self.sin_t, self.pos_t, self.tmp_cs], self.prep_prog)

    def commit(self):
        ttnn.generic_op([self.state, self.d_argmax.partial, self.out_ids], self.commit_prog)

    def read_out(self, n):
        ttnn.copy_device_to_host_tensor(self.out_ids, self.out_ids_h)
        return [int(x) for x in ttnn.to_torch(self.out_ids_h).reshape(-1)[:n].tolist()]
