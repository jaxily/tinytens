"""End-to-end Llama-3.1-8B autoregressive decode on one Blackhole card.

All 7 linear projections of all 32 decoder layers run on the card with the
multi-layer compressed DRAM streaming kernel from stack_matmul.py. q/k/v and
gate/up are fused into single wider matrices so each layer needs four launches.
The lm_head also runs on the same kernel as a BFP8 matrix.

In the default --mode device, RMSNorm, RoPE, KV-cache attention, SiLU and the
residual adds run on the card with stock ttnn ops, joined to the matmul buffers
by kernels/decode_bridge.cpp, and one whole token is replayed as a single trace.
--mode fast fuses the residual add, RMSNorm and layout bridges into the
matmul pipeline (see decode_fused.py). --mode hybrid keeps those ops on the host instead.

Channel orders recorded in a layout file are folded into the embedding table,
the RMSNorm weights and the lm_head at load time, so the residual stream stays
in hardware order and no activation is reordered at run time.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bakeoff_8b import DEFAULT_SNAP, SUITE, chat_ids  # noqa: E402
from bfp import FMT_INDEX, PROJS, pcc  # noqa: E402
from generate_8b import step as cpu_step  # noqa: E402
from llama_stream import Llama  # noqa: E402
from round4_8b import bfp8_table  # noqa: E402

GROUPS = {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"], "gu": ["gate_proj", "up_proj"], "down": ["down_proj"]}
STOP = (128001, 128008, 128009)


def thermal():
    return {os.path.basename(d): int(open(os.path.join(d, "tt_therm_trip_count")).read())
            for d in sorted(glob.glob("/sys/class/tenstorrent/*"))}


def check_thermal():
    t = thermal()
    if any(t.values()):
        raise SystemExit(f"thermal trip: {t}")
    return t


class Layout:
    def __init__(self, path, uniform_fmt, hidden):
        self.lay = dict(np.load(path)) if path else {}
        self.fmt = FMT_INDEX[uniform_fmt]
        ro = self.lay.get("residual_order")
        self.order = torch.from_numpy(ro.astype(np.int64)) if ro is not None else torch.arange(hidden)

    def assign(self, li, p, K, N):
        a = self.lay.get(f"{li}.{p}.a")
        return a if a is not None else np.full((K // 32, N // 32), self.fmt, np.int8)

    def matrix(self, saved, li, p):
        enc = saved[p].float().T
        k, n = self.lay.get(f"{li}.{p}.k"), self.lay.get(f"{li}.{p}.n")
        if k is not None:
            enc = enc[torch.from_numpy(k.astype(np.int64))]
        if n is not None:
            enc = enc[:, torch.from_numpy(n.astype(np.int64))]
        return enc

    def validate(self, layers):
        """The folded orders must be consistent across every projection."""
        ro = self.order.numpy()
        for li in range(layers):
            for p, _ in PROJS:
                side = "n" if p in ("o_proj", "down_proj") else "k"
                o = self.lay.get(f"{li}.{p}.{side}")
                o = np.arange(len(ro)) if o is None else o
                assert np.array_equal(o, ro), f"layer {li} {p} residual order mismatch"
            g, u, d = (self.lay.get(f"{li}.{k}") for k in ("gate_proj.n", "up_proj.n", "down_proj.k"))
            assert (g is None and u is None and d is None) or (np.array_equal(g, u) and np.array_equal(g, d))


def fuse(parts, banks=8):
    """Interleave several matrices bank by bank, keeping each slice in its original bank."""
    slices = [np.array_split(p, banks, axis=1) if isinstance(p, np.ndarray) else p.chunk(banks, 1) for p in parts]
    out = [s[b] for b in range(banks) for s in slices]
    return np.concatenate(out, 1) if isinstance(parts[0], np.ndarray) else torch.cat(out, 1)


def unfuse_index(widths, banks=8):
    """Gather indices that turn a fused output back into [part0 | part1 | ...]."""
    per = [w // banks for w in widths]
    stride = sum(per)
    idx, off = [], 0
    for w in per:
        for b in range(banks):
            idx.append(torch.arange(b * stride + off, b * stride + off + w))
        off += w
    return torch.cat(idx)


BRIDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "decode_bridge.cpp")


class SharedGeometry(S.Geometry):
    """A Geometry that borrows the weight-staging and input buffers of another one."""

    def __init__(self, dev, K, N, share=None, **kw):
        super().__init__(dev, K, N, **kw)
        if share is not None:
            ttnn.deallocate(self.cb1)
            self.cb1 = share.cb1
            if share.K == K:
                ttnn.deallocate(self.a)
                self.a = share.a


class Staging:
    """A host tensor that shares storage with a bf16 torch tensor."""

    def __init__(self, t):
        self.t = t
        self.v = torch.zeros(int(np.prod(list(t.padded_shape))), dtype=torch.bfloat16)
        self.h = ttnn.host_tensor_from_bytes(self.v.view(torch.int16).numpy().view(np.uint8), t.spec)

    def send(self):
        ttnn.copy_host_to_device_tensor(self.h, self.t)

    def recv(self):
        ttnn.copy_device_to_host_tensor(self.t, self.h)
        return self.v


class Group:
    def __init__(self, geo, stack):
        self.g, self.st = geo, stack
        self.fns = [stack.run(i, 1) for i in range(stack.n)]
        self.nc = len(geo.cores)
        self.sin = Staging(geo.a)
        self.sout = Staging(geo.o)

    def put(self, x):
        self.sin.v.view(self.nc, -1).copy_(x.view(1, -1).expand(self.nc, -1))
        self.sin.send()

    def get(self):
        return self.sout.recv().clone()


class Timer:
    def __init__(self):
        self.t = {}
        self.on = False

    def lap(self, name):
        if not self.on:
            return
        now = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + now - self.last
        self.last = now

    def start(self):
        self.last = time.perf_counter()


def shard_cfg(cores, shape, layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


def tile_off(r, c):
    """Byte offset of element (r, c) inside a 32x32 bf16 tile."""
    return ((r // 16) * 2 + c // 16) * 512 + (r % 16) * 32 + (c % 16) * 2


class Bridge:
    """Table-driven copies between a Geometry's flat buffers and sharded tiled tensors."""

    def __init__(self, geo, local, entries, write, broadcast=0):
        self.geo, self.local, self.write, self.bcast = geo, local, write, broadcast

        def xy(core):
            pc = geo.dev.worker_core_from_logical_core(core)
            return pc.x | (pc.y << 8)
        if broadcast:
            entries = [entries[0]] + [[] for _ in entries[1:]]
        n = max(len(e) for e in entries)
        extra = -(-(len(entries) - 1) // 4) if broadcast else 0
        tab = np.zeros((len(entries), n + extra, 4), np.uint32)
        self.ra = ttnn.RuntimeArgs()
        for i, (c, e) in enumerate(zip(geo.cores, entries)):
            self.ra[c.x][c.y] = [len(e)]
            for j, (lo, core, ro, ln, b) in enumerate(e):
                tab[i, j] = (lo, xy(core), ro, ln | (b << 16) | (int(write) << 31))
        self.prefix = []
        if broadcast:
            peers = np.array([xy(c) for c in geo.cores[1:]], np.uint32)
            tab[0, n:].reshape(-1)[:len(peers)] = peers
            self.prefix = [xy(geo.cores[0]), broadcast, len(peers)]
        cfg = shard_cfg(geo.cores, [1, (n + extra) * 4], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.tab = ttnn.from_torch(torch.from_numpy(tab.reshape(len(entries), -1).view(np.int32)), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=geo.dev, memory_config=cfg)
        self.cache = {}

    def __call__(self, *remotes):
        key = tuple(r.buffer_address() for r in remotes)
        prog = self.cache.get(key)
        if prog is None:
            k = ttnn.KernelDescriptor(kernel_source=BRIDGE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self.geo.grid, compile_time_args=[], runtime_args=self.ra,
                                      common_runtime_args=[self.tab.buffer_address(), self.local.buffer_address(), *self.prefix, *key],
                                      config=ttnn.ReaderConfigDescriptor(), defines=[("BROADCAST", "1")] if self.bcast else [])
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.geo.grid, initial_value=0)] if self.bcast else []
            prog = self.cache[key] = ttnn.ProgramDescriptor(kernels=[k], semaphores=sems, cbs=[])
        io = [self.tab, self.local, *remotes] if self.write else [self.tab, *remotes, self.local]
        ttnn.generic_op(io, prog)


def head_table(w, fmt):
    """Quantize the lm_head to fmt in matmul layout."""
    from bfp import qdq
    out = torch.empty_like(w)
    for i in range(0, w.shape[0], 8192):
        out[i:i + 8192] = qdq(w[i:i + 8192].float().T.contiguous(), fmt).T.to(w.dtype)
    return out


class Weights8B:
    """Loads and packs the model into card DRAM."""

    def __init__(self, dev, args, m):
        self.dev, self.m, self.args = dev, m, args
        H = self.H = m.cfg["hidden_size"]
        self.lay = Layout(args.layout, args.uniform, H)
        self.lay.validate(m.nl)
        ro = self.lay.order
        cfg = dict(cpb=args.cpb, sbk=args.sbk, fp32=True)
        self.base = S.dram_used(dev)
        self.groups, self.checks = {}, []
        self.in_norm, self.post_norm = [], []
        for li in range(m.nl):
            saved = torch.load(os.path.join(args.weights, f"{li}.pt"), mmap=True)
            for key, dst, name in (("in_norm", self.in_norm, "input_layernorm"), ("post_norm", self.post_norm, "post_attention_layernorm")):
                w = saved[key] if key in saved else m.W.get(f"model.layers.{li}.{name}.weight")
                dst.append(w[ro].contiguous())
        saved0 = torch.load(os.path.join(args.weights, "0.pt"), mmap=True)
        self.dims = {p: (saved0[p].shape[1], saved0[p].shape[0]) for p, _ in PROJS}
        self.nc = 8 * args.cpb
        first = None
        for name, projs in GROUPS.items():
            K = self.dims[projs[0]][0]
            N = sum(self.dims[p][1] for p in projs)
            g = SharedGeometry(dev, K, N, share=first, **cfg)
            first = first or g
            A = [fuse([self.lay.assign(li, p, *self.dims[p]) for p in projs], self.nc) for li in range(m.nl)]
            x = torch.randn(K).to(torch.bfloat16)
            refs = {}

            def it():
                for li in range(m.nl):
                    saved = torch.load(os.path.join(args.weights, f"{li}.pt"), mmap=True)
                    enc = fuse([self.lay.matrix(saved, li, p) for p in projs], self.nc)
                    if li in (0, m.nl - 1):
                        refs[li] = x.float() @ enc
                    yield S.pack_matrix(enc, A[li])
            t0 = time.time()
            grp = Group(g, S.Stack(g, A, it()))
            grp.put(x)
            for li, r in refs.items():
                grp.fns[li]()
                y = grp.get().float()
                c = dict(group=name, layer=li, pcc=pcc(y, r), rel_err=float((y - r).norm() / r.norm()))
                self.checks.append(c)
                if not (c["pcc"] > 0.999):
                    raise SystemExit(f"bad matmul output {c}")
            print(name, "packed", round(time.time() - t0, 1), "s", grp.st.weight_bytes, flush=True)
            self.groups[name] = grp
            gc.collect()
            check_thermal()
        self.body_bytes = S.dram_used(dev) - self.base

        emb = bfp8_table(m.W.get("model.embed_tokens.weight"), "rows")
        nw, hw = m.head()
        hfmt = getattr(args, "head_fmt", "bfp8")
        hw = bfp8_table(hw, "kn") if hfmt == "bfp8" else head_table(hw, hfmt)
        self.cpu_head = (emb, nw, hw)
        self.emb = emb[:, ro].contiguous()
        self.fnorm = nw[ro].contiguous()
        self.V = hw.shape[0]
        self.head_chunk = getattr(args, "head_chunk", 32768)
        nch = -(-self.V // self.head_chunk)
        g = SharedGeometry(dev, H, self.head_chunk, share=first, **cfg)
        a = np.full((H // 32, self.head_chunk // 32), FMT_INDEX[hfmt], np.int8)

        def hit():
            for c in range(nch):
                part = hw[c * self.head_chunk:(c + 1) * self.head_chunk]
                w = torch.zeros(H, self.head_chunk)
                w[:, :part.shape[0]] = part[:, ro].float().T
                yield S.pack_matrix(w, a)
        t0 = time.time()
        self.head = Group(g, S.Stack(g, [a] * nch, hit()))
        print("head packed", round(time.time() - t0, 1), "s", self.head.st.weight_bytes, flush=True)
        self.head_bytes = S.dram_used(dev) - self.base - self.body_bytes
        self.I = self.dims["gate_proj"][1]
        self.pos = 0


class HybridDecoder(Weights8B):
    def __init__(self, dev, args, m):
        super().__init__(dev, args, m)
        self.in_norm = [w.float() for w in self.in_norm]
        self.post_norm = [w.float() for w in self.post_norm]
        self.fnorm = self.fnorm.float()
        self.qkv_idx = unfuse_index([self.dims[p][1] for p in GROUPS["qkv"]], self.nc)
        L = args.max_len
        self.kc = torch.zeros(m.nl, m.nkv, L, m.hd)
        self.vc = torch.zeros(m.nl, m.nkv, L, m.hd)
        c, s = m.rope(L)
        self.cos, self.sin = c[:, :m.hd // 2], s[:, :m.hd // 2]
        self.timer = Timer()
        self.dram_bytes = S.dram_used(dev)

    def norm(self, x, w):
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean() + self.m.eps)).to(torch.bfloat16).float()
        return (w * y).to(torch.bfloat16)

    def rot(self, x, c, s):
        a, b = x.chunk(2, -1)
        return torch.cat([a * c - b * s, b * c + a * s], -1).to(torch.bfloat16).float()

    def mm(self, name, li, x):
        grp, T = self.groups[name], self.timer
        grp.put(x)
        T.lap("host_to_device")
        grp.fns[li]()
        if T.on:
            ttnn.synchronize_device(self.dev)
        T.lap("matmul")
        y = grp.get()
        T.lap("device_to_host")
        return y

    def forward(self, tok, want_logits=True):
        m, T, p = self.m, self.timer, self.pos
        T.start()
        h = self.emb[tok].float()
        c, s = self.cos[p], self.sin[p]
        H, kvw = self.H, m.nkv * m.hd
        rep = m.nh // m.nkv
        scale = m.hd ** -0.5
        T.lap("embed")
        for li in range(m.nl):
            x = self.norm(h, self.in_norm[li])
            T.lap("rmsnorm")
            qkv = self.mm("qkv", li, x)[self.qkv_idx].float()
            q = self.rot(qkv[:H].view(m.nh, m.hd), c, s)
            k = self.rot(qkv[H:H + kvw].view(m.nkv, m.hd), c, s)
            v = qkv[H + kvw:].view(m.nkv, m.hd)
            T.lap("rope")
            self.kc[li, :, p] = k
            self.vc[li, :, p] = v
            sc = torch.bmm(q.view(m.nkv, rep, m.hd), self.kc[li, :, :p + 1].transpose(1, 2)) * scale
            a = torch.bmm(sc.softmax(-1), self.vc[li, :, :p + 1]).reshape(-1).to(torch.bfloat16)
            T.lap("attention")
            o = self.mm("o", li, a)
            h = (h + o.float()).to(torch.bfloat16).float()
            T.lap("residual")
            x = self.norm(h, self.post_norm[li])
            T.lap("rmsnorm")
            gu = self.mm("gu", li, x)
            gg, uu = gu.float().view(self.nc, 2, -1).unbind(1)
            act = (F.silu(gg).to(torch.bfloat16).float() * uu).to(torch.bfloat16).reshape(-1)
            T.lap("silu")
            d = self.mm("down", li, act)
            h = (h + d.float()).to(torch.bfloat16).float()
            T.lap("residual")
        self.pos += 1
        if not want_logits:
            return None
        self.head.put(self.norm(h, self.fnorm))
        out = torch.empty(len(self.head.fns) * self.head_chunk, dtype=torch.bfloat16)
        for i, f in enumerate(self.head.fns):
            f()
            out[i * self.head_chunk:(i + 1) * self.head_chunk] = self.head.get()
        T.lap("lm_head")
        return out[:self.V].float()

    def breakdown(self, seq):
        self.timer.t = {}
        self.timer.on = True
        t0 = time.perf_counter()
        for t in seq:
            self.forward(t)
        wall = (time.perf_counter() - t0) / len(seq) * 1e3
        self.timer.on = False
        out = {k: v / len(seq) * 1e3 for k, v in self.timer.t.items()}
        out["profiled_wall"] = wall
        return out

    def close(self):
        pass


def capture(dev, fn):
    fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    return tid


def trace_ms(dev, tid, reps=5):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


class DeviceDecoder(Weights8B):
    def __init__(self, dev, args, m, capture_now=True):
        super().__init__(dev, args, m)
        H, hd = self.H, m.hd
        G = self.groups
        cores = G["qkv"].g.cores
        self.ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                         math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.sck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)

        def zeros(shape, mc, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)

        # Residual stream: 8 width shards of 512 columns.
        self.rc = [ttnn.CoreCoord(i, 0) for i in range(8)]
        rgrid = ttnn.CoreRangeSet([ttnn.CoreRange(self.rc[0], self.rc[-1])])
        self.rmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                     ttnn.ShardSpec(rgrid, [32, H // 8], ttnn.ShardOrientation.ROW_MAJOR))
        self.npc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                                               subblock_w=4, block_h=1, block_w=H // 8 // 32, inplace=False)
        self.h = zeros((1, 1, 1, H), self.rmc)
        self.delta = zeros((1, 1, 1, H), self.rmc)

        def gamma(w):
            return ttnn.from_torch(w.view(1, 1, H // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.g_in = [gamma(w) for w in self.in_norm]
        self.g_post = [gamma(w) for w in self.post_norm]
        self.g_f = gamma(self.fnorm)

        def rloc(i):  # i-th 16-element chunk of the residual vector
            t = i // 2
            per = H // 8 // 32
            return self.rc[t // per], (t % per) * 2048 + (i % 2) * 512

        # Heads live on core (0, 0); v on (1, 0) so both caches update in one op.
        self.hc, self.vcore = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)
        self.hmc = shard_cfg([self.hc], [32, hd], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.vmc = shard_cfg([self.vcore], [32, hd], ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        self.q = zeros((1, 1, m.nh, hd), self.hmc)
        self.k = zeros((1, 1, m.nkv, hd), self.hmc)
        self.v = zeros((1, 1, m.nkv, hd), self.vmc)
        self.att = zeros((1, 1, m.nh, hd), self.hmc)
        self.cos_t = zeros((1, 1, 1, hd), self.hmc)
        self.sin_t = zeros((1, 1, 1, hd), self.hmc)

        def hloc(i, core):
            r, c = divmod(i * 16, hd)
            return core, (c // 32) * 2048 + tile_off(r, c % 32)

        # Dense gate/up buffers: each matmul core keeps its 448 values in one tile.
        self.per_i = self.I // self.nc
        assert self.per_i <= 1024
        self.dmc = shard_cfg(cores, [32, 32])
        self.gate = zeros((1, 1, 32, 32 * self.nc), self.dmc)
        self.up = zeros((1, 1, 32, 32 * self.nc), self.dmc)
        self.act = zeros((1, 1, 32, 32 * self.nc), self.dmc)

        L = args.max_len
        self.kv = [(zeros((1, m.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG), zeros((1, m.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG))
                   for _ in range(m.nl)]
        self.kv_bytes = S.dram_used(dev) - self.base - self.body_bytes - self.head_bytes
        self.pos_t = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.pos_h = [ttnn.from_torch(torch.tensor([i], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT) for i in range(L)]
        self.spc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                          q_chunk_size=32, k_chunk_size=min(256, L), exp_approx_mode=False)

        # Bridges.
        nc = self.nc
        g0 = G["qkv"].g
        self.b_in = Bridge(g0, g0.a, [[(i * 32, *rloc(i), 32, 0) for i in range(H // 16)] for _ in cores], False, H * 2)
        self.b_out = {}
        for name in ("o", "down"):
            g = G[name].g
            per = H // nc // 16
            self.b_out[name] = Bridge(g, g.o, [[(j * 32, *rloc(c * per + j), 32, 0) for j in range(per)] for c in range(nc)], True)
        ents = []
        for c in range(nc):
            e, lo = [], 0
            for b, (p, core) in enumerate((("q_proj", self.hc), ("k_proj", self.hc), ("v_proj", self.vcore))):
                per = self.dims[p][1] // nc // 16
                for j in range(per):
                    e.append((lo, *hloc(c * per + j, core), 32, b))
                    lo += 32
            ents.append(e)
        self.b_qkv = Bridge(g0, g0.o, ents, True)
        self.b_att = Bridge(g0, g0.a, [[(i * 32, *hloc(i, self.hc), 32, 0) for i in range(H // 16)] for _ in cores], False, H * 2)
        gg = G["gu"].g
        nb = self.per_i * 2
        self.b_gu = Bridge(gg, gg.o, [[(0, cores[c], 0, nb, 0), (nb, cores[c], 0, nb, 1)] for c in range(nc)], True)
        gd = G["down"].g
        self.b_dn = Bridge(gd, gd.a, [[(j * nb, cores[j], 0, nb, 0) for j in range(nc)] for _ in cores], False)

        # Logits gathered into one flat buffer per matmul core.
        nch = len(self.head.fns)
        per_h = self.head_chunk // nc
        lmc = shard_cfg(cores, [1, per_h * nch], ttnn.TensorMemoryLayout.WIDTH_SHARDED)
        self.logits_t = zeros((1, per_h * nch * nc), lmc, lay=ttnn.ROW_MAJOR_LAYOUT)
        gh = self.head.g
        self.b_head = [Bridge(gh, gh.o, [[(0, cores[c], i * per_h * 2, per_h * 2, 0)] for c in range(nc)], True) for i in range(nch)]
        self.s_logits = Staging(self.logits_t)

        # Per-token inputs.
        self.s_h = Staging(self.h)
        self.h_idx = torch.from_numpy(np.concatenate([(rloc(i)[0].x * (H // 8 // 32) * 1024 + rloc(i)[1] // 2) + np.arange(16) for i in range(H // 16)]))
        self.s_cos, self.s_sin = Staging(self.cos_t), Staging(self.sin_t)
        self.r_idx = torch.from_numpy(np.concatenate([hloc(i, self.hc)[1] // 2 + np.arange(16) for i in range(hd // 16)]))
        c, s = m.rope(L)
        self.cos, self.sin = c.to(torch.bfloat16), s.to(torch.bfloat16)

        self.dram_bytes = S.dram_used(dev)
        self.t_full = capture(dev, self.full) if capture_now else None

    def norm(self, x, w):
        return ttnn.rms_norm(x, weight=w, epsilon=self.m.eps, memory_config=self.rmc, program_config=self.npc,
                             compute_kernel_config=self.ck)

    def rope(self, x):
        return ttnn.experimental.rotary_embedding_hf(x, self.cos_t, self.sin_t, is_decode_mode=True, compute_kernel_config=self.ck)

    def sdpa(self, q, li):
        kc, vc = self.kv[li]
        return ttnn.transformer.scaled_dot_product_attention_decode(q, kc, vc, cur_pos_tensor=self.pos_t, program_config=self.spc,
                                                                    compute_kernel_config=self.sck, memory_config=ttnn.L1_MEMORY_CONFIG)

    def layer(self, li, rec=None):
        G = self.groups

        def op(name, f):
            if rec is None:
                return f()
            rec.setdefault(name, []).append(f)
            return f()
        op("rmsnorm", lambda: self.b_in(self.norm(self.h, self.g_in[li])))
        op("matmul", G["qkv"].fns[li])
        op("bridge", lambda: self.b_qkv(self.q, self.k, self.v))
        kc, vc = self.kv[li]

        def attn():
            q, k = self.rope(self.q), self.rope(self.k)
            ttnn.experimental.paged_fused_update_cache(kc, k, vc, self.v, update_idxs_tensor=self.pos_t)
            a = self.sdpa(q, li)
            ttnn.copy(ttnn.to_memory_config(a, self.hmc), self.att)
        op("attention", attn)
        op("bridge", lambda: self.b_att(self.att))
        op("matmul", G["o"].fns[li])
        op("bridge", lambda: self.b_out["o"](self.delta))
        op("residual", lambda: ttnn.add(self.h, self.delta, output_tensor=self.h))
        op("rmsnorm", lambda: self.b_in(self.norm(self.h, self.g_post[li])))
        op("matmul", G["gu"].fns[li])
        op("bridge", lambda: self.b_gu(self.gate, self.up))
        op("silu", lambda: ttnn.mul(self.gate, self.up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=self.act))
        op("bridge", lambda: self.b_dn(self.act))
        op("matmul", G["down"].fns[li])
        op("bridge", lambda: self.b_out["down"](self.delta))
        op("residual", lambda: ttnn.add(self.h, self.delta, output_tensor=self.h))

    def body(self):
        for li in range(self.m.nl):
            self.layer(li)

    def lm_head(self):
        self.b_in(self.norm(self.h, self.g_f))
        for f, b in zip(self.head.fns, self.b_head):
            f()
            b(self.logits_t)

    def full(self):
        self.body()
        self.lm_head()

    def load(self, tok):
        p = self.pos
        self.s_h.v[self.h_idx] = self.emb[tok]
        self.s_cos.v[self.r_idx] = self.cos[p]
        self.s_sin.v[self.r_idx] = self.sin[p]
        self.s_h.send(); self.s_cos.send(); self.s_sin.send()
        ttnn.copy_host_to_device_tensor(self.pos_h[p], self.pos_t)

    def read(self):
        v = self.s_logits.recv().view(self.nc, len(self.head.fns), -1)
        return v.transpose(0, 1).reshape(-1)[:self.V].float()

    def forward(self, tok, want_logits=True):
        self.load(tok)
        ttnn.execute_trace(self.dev, self.t_full, cq_id=0, blocking=not want_logits)
        self.pos += 1
        return self.read() if want_logits else None

    def breakdown(self, seq):
        dev = self.dev
        full = trace_ms(dev, self.t_full)
        t0 = time.perf_counter()
        for t in seq:
            self.load(t)
            self.read()
        io = (time.perf_counter() - t0) / len(seq) * 1e3
        self.close()
        rec = {}
        for li in range(self.m.nl):
            self.layer(li, rec)
        rec["lm_head"] = [self.lm_head]
        out = {}
        for name, fs in rec.items():
            tid = capture(dev, lambda fs=fs: [f() for f in fs])
            out[name] = trace_ms(dev, tid)
            ttnn.release_trace(dev, tid)
        out["full_trace"] = full
        out["host_io"] = io
        return out

    def close(self):
        if self.t_full is not None:
            ttnn.release_trace(self.dev, self.t_full)
            self.t_full = None


class FastDecoder(DeviceDecoder):
    """DeviceDecoder with a flat residual stream and layout bridges folded into the matmuls."""

    def __init__(self, dev, args, m):
        from decode_fused import FlatNorm, Fused
        super().__init__(dev, args, m, capture_now=False)
        H, hd, nc = self.H, m.hd, self.nc
        G = self.groups
        cores = G["qkv"].g.cores
        root = cores[0]
        self.fn = FlatNorm(G["qkv"].g, m.eps, True, ttnn.MathFidelity.HiFi4)
        self.fh = [self.fn.vec(), self.fn.vec()]
        self.fd = self.fn.vec()
        self.fg_in = [self.fn.vec(w) for w in self.in_norm]
        self.fg_post = [self.fn.vec(w) for w in self.post_norm]
        self.fg_f = self.fn.vec(self.fnorm)
        self.s_fh = Staging(self.fh[0])

        def hloc(i, core):
            r, c = divmod(i * 16, hd)
            return core, (c // 32) * 2048 + tile_off(r, c % 32)

        def iloc(i):
            r, c = divmod(i * 16, hd)
            return (r // 32) * (hd // 32) + c // 32, tile_off(r % 32, c % 32)

        def scatter(base):
            nb = H // nc * 2
            return [[(0, root, c * nb, nb, base)] for c in range(nc)]

        qkv = []
        for c in range(nc):
            e, lo = [], 0
            for b, (p, core) in enumerate((("q_proj", self.hc), ("k_proj", self.hc), ("v_proj", self.vcore))):
                n = self.dims[p][1] // nc // 16
                for j in range(n):
                    e.append((lo, *hloc(c * n + j, core), 32, b))
                    lo += 32
            qkv.append(e)
        nb = self.per_i * 2
        self.f_qkv = Fused(G["qkv"].g, None, qkv)
        att = [(i * 32, *iloc(i), 32, 0) for i in range(H // 16)]
        per = len(att) // nc
        if per * nc == len(att) and per % 2 == 0:
            self.f_o = Fused(G["o"].g, [att[c * per:(c + 1) * per] for c in range(nc)], scatter(1), split_gather=True)
        else:
            self.f_o = Fused(G["o"].g, [att] + [[] for _ in range(nc - 1)], scatter(1), True)
        self.f_gu = Fused(G["gu"].g, None, [[(0, cores[c], 0, nb, 0), (nb, cores[c], 0, nb, 1)] for c in range(nc)])
        self.f_dn = Fused(G["down"].g, [[(j * nb, cores[j], 0, nb, 0) for j in range(nc)] for _ in cores], scatter(1))
        per_h = self.head_chunk // nc
        self.f_head = [Fused(self.head.g, None, [[(0, cores[c], i * per_h * 2, per_h * 2, 0)] for c in range(nc)])
                       for i in range(len(self.head.fns))]
        self.spc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 1),
                                          q_chunk_size=32, k_chunk_size=min(64, args.max_len), exp_approx_mode=args.sdpa_approx)
        self.sck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=False, fp32_dest_acc_en=args.sdpa_fp32, packer_l1_acc=False)
        self.rck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)
        self.t_full = capture(dev, self.full)

    def rope(self, x):
        return ttnn.experimental.rotary_embedding_hf(x, self.cos_t, self.sin_t, is_decode_mode=True, compute_kernel_config=self.rck)

    def layer(self, li, rec=None):
        G = self.groups
        h0, h1 = self.fh

        def op(name, f):
            if rec is None:
                return f()
            rec.setdefault(name, []).append(f)
            return f()
        kc, vc = self.kv[li]
        if li == 0:
            op("rmsnorm", lambda: self.fn(h0, self.fg_in[0]))
        else:
            op("rmsnorm", lambda: self.fn(h1, self.fg_in[li], self.fd, h0))
        op("qkv", lambda: self.f_qkv(G["qkv"].st, li, self.q, self.k, self.v))

        def attn_o():
            q, k = self.rope(self.q), self.rope(self.k)
            ttnn.experimental.paged_fused_update_cache(kc, k, vc, self.v, update_idxs_tensor=self.pos_t)
            self.f_o(G["o"].st, li, self.sdpa(q, li), self.fd)
        op("attention+o", attn_o)
        op("rmsnorm", lambda: self.fn(h0, self.fg_post[li], self.fd, h1))
        op("gu", lambda: self.f_gu(G["gu"].st, li, self.gate, self.up))
        op("silu", lambda: ttnn.mul(self.gate, self.up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=self.act))
        op("down", lambda: self.f_dn(G["down"].st, li, self.act, self.fd))

    def lm_head(self):
        h0, h1 = self.fh
        self.fn(h1, self.fg_f, self.fd, h0)
        for i, f in enumerate(self.f_head):
            f(self.head.st, i, self.logits_t)

    def load(self, tok):
        p = self.pos
        self.s_fh.v.copy_(self.emb[tok])
        self.s_cos.v[self.r_idx] = self.cos[p]
        self.s_sin.v[self.r_idx] = self.sin[p]
        self.s_fh.send(); self.s_cos.send(); self.s_sin.send()
        ttnn.copy_host_to_device_tensor(self.pos_h[p], self.pos_t)

    def breakdown(self, seq):
        dev = self.dev
        full = trace_ms(dev, self.t_full)
        t0 = time.perf_counter()
        for t in seq:
            self.load(t)
            self.read()
        io = (time.perf_counter() - t0) / len(seq) * 1e3
        self.close()
        rec = {}
        for li in range(self.m.nl):
            self.layer(li, rec)
        rec["lm_head"] = [self.lm_head]
        from decode_fused import Fused
        plain = [(Fused(g.g), g.st) for g in self.groups.values()]
        rec["matmul_only"] = [(lambda f=f, st=st, i=i: f(st, i)) for f, st in plain for i in range(st.n)]
        out = {}
        for name, fs in rec.items():
            tid = capture(dev, lambda fs=fs: [f() for f in fs])
            out[name] = trace_ms(dev, tid)
            ttnn.release_trace(dev, tid)
        out["full_trace"] = full
        out["host_io"] = io
        return out


def cpu_reference(m, weights, head, prompts, seqs):
    """Teacher-forced CPU logits using generate_8b.step, with every prompt starting at position 0."""
    emb, nw, hw = head
    norms = [(m.W.get(f"model.layers.{i}.input_layernorm.weight"), m.W.get(f"model.layers.{i}.post_attention_layernorm.weight")) for i in range(m.nl)]
    B = len(prompts)
    full = [list(p) + list(s[:-1]) for p, s in zip(prompts, seqs)]
    L = max(len(f) for f in full)
    ids = torch.zeros(B, L, dtype=torch.long)
    for i, f in enumerate(full):
        ids[i, :len(f)] = torch.tensor(f)
    valid = torch.ones(B, L, dtype=torch.bool)
    h = emb[ids]
    cs = m.rope(L)
    for i in range(m.nl):
        Lw = dict(torch.load(os.path.join(weights, f"{i}.pt"), mmap=True))
        Lw.setdefault("in_norm", norms[i][0])
        Lw.setdefault("post_norm", norms[i][1])
        h = cpu_step(m, h, Lw, cs, {}, valid)
        del Lw
    out = []
    for i, (p, s) in enumerate(zip(prompts, seqs)):
        hs = h[i, len(p) - 1:len(p) - 1 + len(s)]
        out.append(m.logits(hs, nw, hw))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--weights", required=True, help="directory of saved per-layer .pt weights")
    ap.add_argument("--layout", default="", help="tile layout .npz; empty means a uniform format")
    ap.add_argument("--uniform", default="bfp4", choices=["bfp8", "bfp4", "bfp2"])
    ap.add_argument("--prompts", default="factual,math,code,json")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--cpb", type=int, default=4)
    ap.add_argument("--sbk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mode", default="device", choices=["device", "fast", "hybrid"])
    ap.add_argument("--head-fmt", default="bfp8", choices=["bfp8", "bfp4"])
    ap.add_argument("--head-chunk", type=int, default=32768)
    ap.add_argument("--sdpa-fp32", action="store_true")
    ap.add_argument("--sdpa-approx", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip the CPU reference comparison")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    m = Llama(args.snap)
    wanted = args.prompts.split(",")
    items = [(n, chat_ids(tok, p)) for n, p, _ in SUITE if n in wanted]
    assert max(len(s) for _, s in items) + args.tokens <= args.max_len
    res = {"recipe": args.recipe, "mode": args.mode, "head_fmt": args.head_fmt, "device": os.environ.get("TT_VISIBLE_DEVICES"), "tokens": args.tokens, "thermal_before": check_thermal(), "samples": {}}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
    seqs, logits = [], []
    try:
        D = {"device": DeviceDecoder, "fast": FastDecoder, "hybrid": HybridDecoder}[args.mode](dev, args, m)
        res.update(dram_bytes=D.dram_bytes, body_bytes=D.body_bytes, head_bytes=D.head_bytes, kv_bytes=getattr(D, "kv_bytes", 0),
                   dram_total=S.dram_total(dev), checks=D.checks)
        torch.set_num_threads(args.threads)
        # Warm up every program once.
        D.forward(items[0][1][0])
        D.pos = 0
        times, prefill = [], []
        for n, ids in items:
            D.pos = 0
            t0 = time.perf_counter()
            for t in ids[:-1]:
                D.forward(t, want_logits=False)
            lg = D.forward(ids[-1])
            prefill.append(time.perf_counter() - t0)
            seq, lgs = [], []
            for i in range(args.tokens):
                lgs.append(lg.to(torch.bfloat16))
                nxt = int(lg.argmax())
                seq.append(nxt)
                if i + 1 < args.tokens:
                    t1 = time.perf_counter()
                    lg = D.forward(nxt)
                    times.append(time.perf_counter() - t1)
            seqs.append(seq)
            logits.append(torch.stack(lgs).float())
            cut = seq
            for st in STOP:
                if st in cut:
                    cut = cut[:cut.index(st)]
            text = tok.decode(cut, clean_up_tokenization_spaces=False)
            res["samples"][n] = {"text": text, "ids": seq, "prompt_tokens": len(ids)}
            print(f"[{n}] {text!r}", flush=True)
            check_thermal()
        D.pos = 0
        for t in items[0][1]:
            D.forward(t, want_logits=False)
        res["breakdown_ms"] = D.breakdown(seqs[0][:16])
        ms = np.array(times) * 1e3
        res.update(ms_per_token=float(ms.mean()), ms_min=float(ms.min()), ms_max=float(ms.max()), ms_median=float(np.median(ms)), tok_s=float(1e3 / ms.mean()),
                   prefill_s=prefill)
        print(json.dumps({k: res[k] for k in ("ms_per_token", "ms_median", "tok_s", "dram_bytes", "breakdown_ms")}), flush=True)
        head = D.cpu_head
        D.close()
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)
    if not args.no_verify:
        torch.set_num_threads(os.cpu_count())
        ref = cpu_reference(m, args.weights, head, [s for _, s in items], seqs)
        agree = {}
        for (n, _), r, c, seq in zip(items, ref, logits, seqs):
            top = r.argmax(-1)
            match = (top == torch.tensor(seq))
            kl = F.kl_div(c.log_softmax(-1), r.log_softmax(-1), log_target=True, reduction="none").sum(-1)
            agree[n] = dict(top1=float(match.float().mean()), first_mismatch=int((~match).nonzero()[0]) if (~match).any() else None,
                            pcc=float(np.mean([pcc(a, b) for a, b in zip(c, r)])), kl=float(kl.mean()),
                            first_pcc=pcc(c[0], r[0]))
        res["agreement"] = agree
        print(json.dumps(agree), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
