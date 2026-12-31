"""Config-driven end-to-end Llama-family decode on one Blackhole card.

Geometry comes from the model's config.json, so the same runner covers
Llama-3.1-8B and Llama-3.3-70B. Each token is one device trace built from the
fused kernels in decode_fused.py.

Weight sources
  --weights DIR      per-layer .pt files written by the round scripts
  --packed DIR       pre-packed per-layer files written by pack_70b_stream.py
  --synthetic        synthetic weights in a layout resampled from --layout,
                     used to check that a geometry fits and runs
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bakeoff_8b import DEFAULT_SNAP, SUITE, build_eval, chat_ids  # noqa: E402
from bench_stack_70b import resample  # noqa: E402
from bfp import FMT_INDEX, PROJS, pcc, qdq, qdq_bfp2_mse  # noqa: E402
from decode_8b_card import (  # noqa: E402
    GROUPS, STOP, Layout, SharedGeometry, Staging, capture, check_thermal, cpu_reference, fuse, head_table,
    shard_cfg, thermal, tile_off, trace_ms,
)
from decode_fused import DeviceArgmax, FlatNorm, Fused, WholeTokenStepper  # noqa: E402
from llama_stream import Llama  # noqa: E402


class Config:
    """Llama geometry and RoPE tables from a config.json."""

    def __init__(self, path):
        c = self.cfg = json.load(open(path))
        if c.get("model_type", "llama") != "llama":
            raise SystemExit(f"unsupported model_type {c.get('model_type')}")
        if c.get("attention_bias") or c.get("mlp_bias"):
            raise SystemExit("biased projections are not supported")
        self.H, self.I, self.nl, self.V = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["vocab_size"]
        self.nh, self.nkv = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
        self.hd = c.get("head_dim") or self.H // self.nh
        self.eps = c["rms_norm_eps"]
        self.qw, self.kvw = self.nh * self.hd, self.nkv * self.hd
        H, I = self.H, self.I
        self.dims = {"q_proj": (H, self.qw), "k_proj": (H, self.kvw), "v_proj": (H, self.kvw), "o_proj": (self.qw, H),
                     "gate_proj": (H, I), "up_proj": (H, I), "down_proj": (I, H)}
        inv = 1.0 / (c.get("rope_theta", 10000.0) ** (torch.arange(0, self.hd, 2).float() / self.hd))
        rs = c.get("rope_scaling")
        if rs:
            kind = rs.get("rope_type", rs.get("type"))
            if kind != "llama3":
                raise SystemExit(f"unsupported rope scaling {kind}")
            wl = 2 * math.pi / inv
            old = rs["original_max_position_embeddings"]
            lo, hi = old / rs["low_freq_factor"], old / rs["high_freq_factor"]
            scaled = inv / rs["factor"]
            sm = (old / wl - rs["low_freq_factor"]) / (rs["high_freq_factor"] - rs["low_freq_factor"])
            inv = torch.where(wl < hi, inv, torch.where(wl > lo, scaled, (1 - sm) * scaled + sm * inv))
        self.inv_freq = inv

    def rope(self, T):
        f = torch.outer(torch.arange(T).float(), self.inv_freq)
        e = torch.cat([f, f], -1)
        return e.cos(), e.sin()


class SavedSource:
    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args
        self.m = Llama(args.snap)
        self.lay = Layout(args.layout, args.uniform, cfg.H)
        self.lay.validate(cfg.nl)
        self.ro = self.lay.order

    def assign(self, li, p):
        return self.lay.assign(li, p, *self.cfg.dims[p])

    def packed(self, li, projs, nc):
        saved = torch.load(os.path.join(self.args.weights, f"{li}.pt"), mmap=True)
        enc = fuse([self.lay.matrix(saved, li, p) for p in projs], nc)
        a = fuse([self.assign(li, p) for p in projs], nc)
        return S.pack_matrix(enc, a), enc

    def norms(self, li):
        saved = torch.load(os.path.join(self.args.weights, f"{li}.pt"), mmap=True)
        out = []
        for key, name in (("in_norm", "input_layernorm"), ("post_norm", "post_attention_layernorm")):
            w = saved[key] if key in saved else self.m.W.get(f"model.layers.{li}.{name}.weight")
            out.append(w[self.ro].contiguous())
        return out

    def tables(self):
        emb = head_table_rows(self.m.W.get("model.embed_tokens.weight"))
        nw, hw = self.m.head()
        hw = head_table(hw, self.args.head_fmt)
        self.cpu_head = (emb, nw, hw)
        return emb[:, self.ro].contiguous(), nw[self.ro].contiguous(), hw[:, self.ro].contiguous()


def head_table_rows(w):
    from round4_8b import bfp8_table
    return bfp8_table(w, "rows")


class PackedSource:
    """Reads the per-layer files produced by pack_70b_stream.py."""

    def __init__(self, cfg, args):
        self.cfg, self.dir = cfg, args.packed
        self.meta = json.load(open(os.path.join(self.dir, "packed.json")))
        if self.meta["cores"] != 8 * args.cpb:
            raise SystemExit(f"packed for {self.meta['cores']} cores")
        if self.meta["layers"] != cfg.nl:
            raise SystemExit(f"packed {self.meta['layers']} of {cfg.nl} layers")
        if self.meta.get("head_fmt", args.head_fmt) != args.head_fmt:
            raise SystemExit(f"packed lm_head is {self.meta['head_fmt']}")
        Layout(os.path.join(self.dir, "layout.npz"), "bfp4", cfg.H).validate(cfg.nl)
        self.lay = dict(np.load(os.path.join(self.dir, "layout.npz")))
        self.ro = torch.from_numpy(self.lay["residual_order"].astype(np.int64))
        self.args = args

    def assign(self, li, p):
        return self.lay[f"{li}.{p}.a"]

    def packed(self, li, projs, nc):
        name = next(g for g, ps in GROUPS.items() if ps == projs)
        d = torch.load(os.path.join(self.dir, f"{li}.pt"), mmap=True)
        parts = [d[name][b].numpy() for b in range(8)]
        a = fuse([self.assign(li, p) for p in projs], nc)
        want = S.TILE_BYTES[S.bank_order(a)].sum(1)
        if any(p.size != w for p, w in zip(parts, want)):
            raise SystemExit(f"layer {li} {name}: packed bytes do not match the layout")
        enc = (parts, a) if li == getattr(self.args, "verify_layer", 0) and not self.args.no_verify else None
        return parts, enc

    def norms(self, li):
        d = torch.load(os.path.join(self.dir, f"{li}.pt"), mmap=True)
        return d["in_norm"].clone(), d["post_norm"].clone()

    def tables(self):
        t = torch.load(os.path.join(self.dir, "tables.pt"), mmap=True)
        return t["emb"], t["norm"], t["head"]


class SyntheticSource:
    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args
        self.src = dict(np.load(args.layout))
        self.src_nl = 1 + max(int(k.split(".")[0]) for k in self.src if k.endswith(".a"))
        self.cache = {}
        self.chunk = args.chunk

    def assign(self, li, p):
        c0 = li // self.chunk * self.chunk
        key = (c0, p)
        if key not in self.cache:
            K, N = self.cfg.dims[p]
            span = range(c0, min(c0 + self.chunk, self.cfg.nl))
            srcs = [self.src[f"{(i * self.src_nl) // self.cfg.nl}.{p}.a"] for i in span]
            share = float(np.mean([(s == FMT_INDEX["bfp4"]).mean() for s in srcs]))
            self.cache[key] = resample(srcs[0], K, N, share=share)
        return self.cache[key]

    def packed(self, li, projs, nc):
        c0 = li // self.chunk * self.chunk
        key = ("packed", c0, projs[0])
        if key in self.cache:
            return self.cache[key], None
        for k in [k for k in self.cache if k[0] == "packed"]:
            del self.cache[k]
        K = self.cfg.dims[projs[0]][0]
        N = sum(self.cfg.dims[p][1] for p in projs)
        a = fuse([self.assign(li, p) for p in projs], nc)
        enc = torch.empty(K, N)
        is4 = torch.from_numpy(a == FMT_INDEX["bfp4"])
        for r in range(0, K, 256):
            w = torch.randn(256, N).mul_(0.5 / math.sqrt(K))
            m = is4[r // 32:r // 32 + 8].repeat_interleave(32, 0).repeat_interleave(32, 1)
            enc[r:r + 256] = torch.where(m, qdq(w, "bfp4"), qdq_bfp2_mse(w))
        self.cache[key] = S.pack_matrix(enc, a)
        return self.cache[key], enc

    def norms(self, li):
        return torch.ones(self.cfg.H, dtype=torch.bfloat16), torch.ones(self.cfg.H, dtype=torch.bfloat16)

    def tables(self):
        V, H = self.cfg.V, self.cfg.H
        emb = torch.empty(V, H, dtype=torch.bfloat16)
        head = torch.empty(V, H, dtype=torch.bfloat16)
        for i in range(0, V, 8192):
            n = min(8192, V - i)
            emb[i:i + n] = (torch.randn(n, H) * 0.02).to(torch.bfloat16)
            head[i:i + n] = qdq((torch.randn(H, n) / math.sqrt(H)), self.args.head_fmt).T.to(torch.bfloat16)
        return emb, torch.ones(H, dtype=torch.bfloat16), head


class HeadStack:
    """The lm_head as one DRAM stack per chunk, so only one chunk is staged on the host."""

    def __init__(self, geo, a, chunks):
        self.parts = [S.Stack(geo, [a], [c]) for c in chunks]
        self.n = len(self.parts)
        self.weight_bytes = sum(p.weight_bytes for p in self.parts)

    def __getitem__(self, i):
        return self.parts[i], 0


def reference(x, enc):
    """x @ enc on the CPU; packed inputs are unpacked one DRAM bank at a time."""
    if not isinstance(enc, tuple):
        return x @ enc
    parts, a = enc
    order = S.bank_order(a, len(parts))
    return torch.cat([x @ S.unpack_bank(p, order[b], a.shape[0]) for b, p in enumerate(parts)])


class LlamaDecoder:
    def __init__(self, dev, cfg, src, args, layer_start=0, layer_end=None, has_emb=True, has_head=True):
        self.dev, self.cfg, self.args = dev, cfg, args
        self.layer_start = layer_start
        self.layer_end = cfg.nl if layer_end is None else layer_end
        self.n_local = self.layer_end - self.layer_start
        self.has_emb = has_emb
        self.has_head = has_head
        H, hd = cfg.H, cfg.hd
        nc = self.nc = 8 * args.cpb
        kw = dict(cpb=args.cpb, sbk=args.sbk, fp32=True)
        self.base = S.dram_used(dev)
        self.geo, self.st, self.checks = {}, {}, []
        first = None
        for name, projs in GROUPS.items():
            K = cfg.dims[projs[0]][0]
            N = sum(cfg.dims[p][1] for p in projs)
            g = SharedGeometry(dev, K, N, share=first, **kw)
            g.ring = args.ring
            first = first or g
            self.geo[name] = g
            x = torch.randn(K).to(torch.bfloat16)
            self.st[name] = [None] * self.n_local
            t0 = time.time()
            step = args.chunk if args.synthetic or args.packed else self.n_local
            for c0 in range(self.layer_start, self.layer_end, step):
                span = list(range(c0, min(c0 + step, self.layer_end)))
                A = [fuse([src.assign(li, p) for p in projs], nc) for li in span]
                ref = {}

                def it():
                    for li in span:
                        parts, enc = src.packed(li, projs, nc)
                        if enc is not None and li == self.layer_start:
                            ref[li] = reference(x.float(), enc)
                        yield parts
                st = S.Stack(g, A, it())
                for j, li in enumerate(span):
                    self.st[name][li - self.layer_start] = (st, j)
                for li, r in ref.items():
                    g.set_input(x)
                    chk = Fused(g)
                    chk(st, li - c0)
                    y = g.output().reshape(-1)
                    c = dict(group=name, layer=li, pcc=pcc(y, r), rel_err=float((y - r).norm() / r.norm()))
                    self.checks.append(c)
                    ttnn.deallocate(chk.tab)
                    if not c["pcc"] > 0.999:
                        raise SystemExit(f"bad matmul output {c}")
                gc.collect()
            print(name, "loaded", round(time.time() - t0, 1), "s", S.dram_used(dev) - self.base, flush=True)
            check_thermal()
        self.body_bytes = S.dram_used(dev) - self.base

        emb, fnorm, head = src.tables()
        self.emb = emb if has_emb else None
        self.head_chunk = args.head_chunk
        nch = -(-cfg.V // self.head_chunk)
        if has_head:
            gh = self.ghead = SharedGeometry(dev, H, self.head_chunk, share=first, **kw)
            gh.ring = args.ring
            a = np.full((H // 32, self.head_chunk // 32), FMT_INDEX[args.head_fmt], np.int8)

            def hit():
                per = self.head_chunk // 8
                for c in range(nch):
                    out = []
                    for b in range(8):
                        s0 = c * self.head_chunk + b * per
                        part = head[s0:s0 + per]
                        w = torch.zeros(H, per)
                        w[:, :part.shape[0]] = part.float().T
                        out += S.pack_matrix(w, a[:, b * per // 32:(b + 1) * per // 32], banks=1)
                    yield out
            self.head = HeadStack(gh, a, hit())
            self.head_bytes = S.dram_used(dev) - self.base - self.body_bytes
        else:
            gh = self.ghead = None
            self.head = None
            self.head_bytes = 0
        del head
        if not has_emb:
            del emb
        gc.collect()

        def zeros(shape, mc, lay=ttnn.TILE_LAYOUT, dt=ttnn.bfloat16):
            return ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)

        g0 = self.geo["qkv"]
        cores = g0.cores
        root = cores[0]
        self.fn = FlatNorm(g0, cfg.eps, True, ttnn.MathFidelity.HiFi4)
        self.fh = [self.fn.vec(), self.fn.vec()]
        self.fd = self.fn.vec()
        nw = [w for li in range(self.layer_start, self.layer_end) for w in src.norms(li)] + ([fnorm] if has_head else [])
        gs = self.fn.dram_gammas(nw)
        if has_head:
            self.g_in, self.g_post, self.g_f = gs[0:-1:2], gs[1:-1:2], gs[-1]
        else:
            self.g_in, self.g_post, self.g_f = gs[0::2], gs[1::2], None

        HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        self.hc, self.vc = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)
        qrows = -(-cfg.nh // 32) * 32
        qmc = shard_cfg([self.hc], [qrows, hd], HS)
        kmc = shard_cfg([self.hc], [32, hd], HS)
        vmc = shard_cfg([self.vc], [32, hd], HS)
        self.q = zeros((1, 1, cfg.nh, hd), qmc)
        self.k = zeros((1, 1, cfg.nkv, hd), kmc)
        self.v = zeros((1, 1, cfg.nkv, hd), vmc)
        self.cos_t = zeros((1, 1, 1, hd), kmc)
        self.sin_t = zeros((1, 1, 1, hd), kmc)

        per_i = cfg.I // nc
        assert per_i <= 1024, "raise --cpb so each core's gate slice fits one tile"
        dmc = shard_cfg(cores, [32, 32])
        self.gate = zeros((1, 1, 32, 32 * nc), dmc)
        self.up = zeros((1, 1, 32, 32 * nc), dmc)
        self.act = zeros((1, 1, 32, 32 * nc), dmc)

        L = args.max_len
        kdt = ttnn.bfloat8_b if args.kv_bfp8 else ttnn.bfloat16
        self.kv = [(zeros((1, cfg.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG, dt=kdt),
                    zeros((1, cfg.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG, dt=kdt)) for _ in range(self.n_local)]
        self.kv_bytes = S.dram_used(dev) - self.base - self.body_bytes - self.head_bytes
        self.pos_t = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.pos_h = [ttnn.from_torch(torch.tensor([i], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT) for i in range(L)]
        self.spc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 1),
                                          q_chunk_size=32, k_chunk_size=min(64, L), exp_approx_mode=False)
        self.sck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=False, fp32_dest_acc_en=args.sdpa_fp32, packer_l1_acc=False)
        self.rck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)

        def page(i):
            r, c = divmod(i * 16, hd)
            return (r // 32) * (hd // 32) + c // 32, tile_off(r % 32, c % 32)

        def hloc(i, core):
            pg, off = page(i)
            return core, pg * 2048 + off

        def scatter(base):
            nb = H // nc * 2
            return [[(0, root, c * nb, nb, base)] for c in range(nc)]

        qkv = []
        for c in range(nc):
            e, lo = [], 0
            for b, (p, core) in enumerate((("q_proj", self.hc), ("k_proj", self.hc), ("v_proj", self.vc))):
                n = cfg.dims[p][1] // nc // 16
                for j in range(n):
                    e.append((lo, *hloc(c * n + j, core), 32, b))
                    lo += 32
            qkv.append(e)
        nb = per_i * 2
        self.f_qkv = Fused(g0, None, qkv)
        att = [(i * 32, *page(i), 32, 0) for i in range(cfg.qw // 16)]
        per = len(att) // nc
        if per * nc == len(att) and per % 2 == 0:
            self.f_o = Fused(self.geo["o"], [att[c * per:(c + 1) * per] for c in range(nc)], scatter(1), split_gather=True)
        else:
            self.f_o = Fused(self.geo["o"], [att] + [[] for _ in range(nc - 1)], scatter(1), True)
        self.f_gu = Fused(self.geo["gu"], None, [[(0, cores[c], 0, nb, 0), (nb, cores[c], 0, nb, 1)] for c in range(nc)])
        self.f_dn = Fused(self.geo["down"], [[(j * nb, cores[j], 0, nb, 0) for j in range(nc)] for _ in cores], scatter(1))
        per_h = self.head_chunk // nc
        if has_head:
            lmc = shard_cfg(cores, [1, per_h * nch])
            self.logits_t = zeros((1, per_h * nch * nc), lmc, lay=ttnn.ROW_MAJOR_LAYOUT)
            self.f_head = [Fused(gh, None, [[(0, cores[c], i * per_h * 2, per_h * 2, 0)] for c in range(nc)]) for i in range(nch)]
            self.s_logits = Staging(self.logits_t)
            self.s_h1 = self.s_fd = None
        else:
            self.logits_t = self.f_head = self.s_logits = None
            self.s_h1, self.s_fd = Staging(self.fh[1]), Staging(self.fd)
        self.s_h = Staging(self.fh[0])
        self.s_cos, self.s_sin = Staging(self.cos_t), Staging(self.sin_t)
        self.r_idx = torch.from_numpy(np.concatenate([hloc(i, self.hc)[1] // 2 + np.arange(16) for i in range(hd // 16)]))
        c, s = cfg.rope(L)
        self.cos, self.sin = c.to(torch.bfloat16), s.to(torch.bfloat16)
        self.pos = 0
        self.t_whole = None
        if getattr(args, "whole_trace", False):
            self.d_argmax = DeviceArgmax(gh, nch, per_h, cfg.V)
            self.stepper = WholeTokenStepper(g0, self.emb, self.cos, self.sin, self.fh[0], self.cos_t, self.sin_t,
                                             self.hc, self.pos_t, self.d_argmax, max_tokens=max(args.tokens, 64))
            self.dram_bytes = S.dram_used(dev)
            self.t_full = capture(dev, self.full)
            self.t_whole = capture(dev, self.whole_step)
        else:
            self.dram_bytes = S.dram_used(dev)
            self.t_full = capture(dev, self.full)

    def rope(self, x):
        return ttnn.experimental.rotary_embedding_hf(x, self.cos_t, self.sin_t, is_decode_mode=True, compute_kernel_config=self.rck)

    def layer(self, li, rec=None):
        h0, h1 = self.fh
        kc, vc = self.kv[li]

        def op(name, f):
            if rec is not None:
                rec.setdefault(name, []).append(f)
            return f()
        if li == 0:
            op("rmsnorm", lambda: self.fn(h0, self.g_in[0]))
        else:
            op("rmsnorm", lambda: self.fn(h1, self.g_in[li], self.fd, h0))
        op("qkv", lambda: self.f_qkv(*self.st["qkv"][li], self.q, self.k, self.v))

        def attn_o():
            q, k = self.rope(self.q), self.rope(self.k)
            ttnn.experimental.paged_fused_update_cache(kc, k, vc, self.v, update_idxs_tensor=self.pos_t)
            a = ttnn.transformer.scaled_dot_product_attention_decode(q, kc, vc, cur_pos_tensor=self.pos_t, program_config=self.spc,
                                                                     compute_kernel_config=self.sck, memory_config=ttnn.L1_MEMORY_CONFIG)
            self.f_o(*self.st["o"][li], a, self.fd)
        op("attention+o", attn_o)
        op("rmsnorm", lambda: self.fn(h0, self.g_post[li], self.fd, h1))
        op("gu", lambda: self.f_gu(*self.st["gu"][li], self.gate, self.up))
        op("silu", lambda: ttnn.mul(self.gate, self.up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=self.act))
        op("down", lambda: self.f_dn(*self.st["down"][li], self.act, self.fd))

    def lm_head(self):
        h0, h1 = self.fh
        self.fn(h1, self.g_f, self.fd, h0)
        for i, f in enumerate(self.f_head):
            f(*self.head[i], self.logits_t)

    def full(self):
        for li in range(self.n_local):
            self.layer(li)
        if self.has_head:
            self.lm_head()

    def whole_step(self):
        self.stepper.prep()
        self.full()
        self.d_argmax(self.logits_t)
        self.stepper.commit()

    def load(self, tok):
        p = self.pos
        self.s_h.v.copy_(self.emb[tok])
        self.s_cos.v[self.r_idx] = self.cos[p]
        self.s_sin.v[self.r_idx] = self.sin[p]
        self.s_h.send(); self.s_cos.send(); self.s_sin.send()
        ttnn.copy_host_to_device_tensor(self.pos_h[p], self.pos_t)

    def load_hidden(self, h_vec):
        p = self.pos
        self.s_h.v.copy_(h_vec)
        self.s_cos.v[self.r_idx] = self.cos[p]
        self.s_sin.v[self.r_idx] = self.sin[p]
        self.s_h.send(); self.s_cos.send(); self.s_sin.send()
        ttnn.copy_host_to_device_tensor(self.pos_h[p], self.pos_t)

    def read(self):
        v = self.s_logits.recv().view(self.nc, self.head.n, -1)
        return v.transpose(0, 1).reshape(-1)[:self.cfg.V].float()

    def read_hidden(self):
        return (self.s_h1.recv().float() + self.s_fd.recv().float()).to(torch.bfloat16)

    def forward(self, tok_or_h, want_logits=True):
        if self.has_emb:
            self.load(tok_or_h)
        else:
            self.load_hidden(tok_or_h)
        ttnn.execute_trace(self.dev, self.t_full, cq_id=0, blocking=self.has_head and not want_logits)
        self.pos += 1
        if not self.has_head:
            return self.read_hidden()
        return self.read() if want_logits else None

    def breakdown(self):
        dev = self.dev
        full = trace_ms(dev, self.t_full)
        t0 = time.perf_counter()
        for _ in range(16):
            self.load(0)
            self.read()
        io = (time.perf_counter() - t0) / 16 * 1e3
        self.close()
        rec = {}
        for li in range(self.cfg.nl):
            self.layer(li, rec)
        rec["lm_head"] = [self.lm_head]
        plain = {name: Fused(g) for name, g in self.geo.items()}
        rec["matmul_only"] = [(lambda f=plain[name], st=st, j=j: f(st, j)) for name, g in self.st.items() for st, j in g]
        out = {}
        for name, fs in rec.items():
            tid = capture(dev, lambda fs=fs: [f() for f in fs])
            out[name] = trace_ms(dev, tid, 3)
            ttnn.release_trace(dev, tid)
        out["full_trace"] = full
        out["host_io"] = io
        self.bandwidth = {}
        ph = Fused(self.ghead)
        groups = {name: [(plain[name], st, j) for st, j in g] for name, g in self.st.items()}
        groups["lm_head"] = [(ph, *self.head[i]) for i in range(self.head.n)]
        for name, calls in groups.items():
            tid = capture(dev, lambda calls=calls: [f(st, j) for f, st, j in calls])
            ms = trace_ms(dev, tid, 3)
            ttnn.release_trace(dev, tid)
            nb = sum(st.weight_bytes for st in {id(st): st for _, st, _ in calls}.values())
            self.bandwidth[name] = dict(bytes=nb, ms=ms, gbps=nb / (ms * 1e6))
        return out

    def close(self):
        if self.t_whole is not None:
            ttnn.release_trace(self.dev, self.t_whole)
            self.t_whole = None
        if self.t_full is not None:
            ttnn.release_trace(self.dev, self.t_full)
            self.t_full = None


def load_tokenizer(path):
    """Load a tokenizer and keep tokenizer.json's own BPE if the declared class rewrites it.

    DeepSeek-R1-Distill-Llama declares LlamaTokenizerFast, which newer transformers
    releases rebuild as a SentencePiece tokenizer that drops spaces.
    """
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    tok = AutoTokenizer.from_pretrained(path)
    probe = "What is the capital of Australia? 42"
    raw = Tokenizer.from_file(os.path.join(path, "tokenizer.json")).encode(probe, add_special_tokens=False).ids
    if tok(probe, add_special_tokens=False)["input_ids"] != raw:
        tok = PreTrainedTokenizerFast.from_pretrained(path)
        if tok(probe, add_special_tokens=False)["input_ids"] != raw:
            raise SystemExit(f"tokenizer in {path} does not match its tokenizer.json")
    return tok


def prompt_ids(tok, prompt):
    """Use the model's own chat template for DeepSeek-R1 distills, else the Llama-3 format."""
    if "<｜User｜>" in (getattr(tok, "chat_template", None) or ""):
        s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return tok(s, add_special_tokens=False)["input_ids"]
    return chat_ids(tok, prompt)


def score(D, seq, s, e):
    """Teacher-forced NLL of seq[s:e] on the card."""
    D.pos = 0
    for t in seq[:s - 1]:
        D.forward(int(t), want_logits=False)
    tot = 0.0
    for i in range(s, e):
        lg = D.forward(int(seq[i - 1]))
        tot -= float(torch.log_softmax(lg, -1)[int(seq[i])])
    check_thermal()
    return tot


def evaluate_card(D, tok, args):
    out = {}
    if args.eval_text:
        batch, meta = build_eval(tok, open(args.eval_text).read())
        nll, n, per = 0.0, 0, {}
        for bi, (name, s, e) in enumerate(meta):
            v = score(D, batch[bi], s, e)
            if name == "ppl":
                nll += v
                n += e - s
            else:
                per[name] = v / (e - s)
        out.update(ppl=math.exp(nll / n), ppl_tokens=n, suite_nll=float(np.mean(list(per.values()))), suite=per)
        print(json.dumps(out), flush=True)
    if args.held_text:
        cw, k = 256, args.held_windows
        ids = tok(open(args.held_text).read()[: k * cw * 8], add_special_tokens=False)["input_ids"]
        assert len(ids) >= k * cw
        nll = sum(score(D, [tok.bos_token_id] + ids[i * cw:(i + 1) * cw], 1, cw + 1) for i in range(k))
        out["held"] = dict(ppl=math.exp(nll / (k * cw)), tokens=k * cw)
        print(json.dumps(out["held"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap", default="", help="directory holding config.json and the tokenizer; defaults to --packed when set")
    ap.add_argument("--config", default="", help="config.json path; defaults to <snap>/config.json")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--packed", default="")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--layout", default="")
    ap.add_argument("--uniform", default="bfp4", choices=["bfp8", "bfp4", "bfp2"])
    ap.add_argument("--prompts", default="factual,math,code,json")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--cpb", type=int, default=4)
    ap.add_argument("--sbk", type=int, default=64)
    ap.add_argument("--ring", action="store_true", help="use the stock round-robin DRAM read handoff")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--head-fmt", default="bfp8", choices=["bfp8", "bfp4"])
    ap.add_argument("--head-chunk", type=int, default=32768)
    ap.add_argument("--kv-bfp8", action="store_true")
    ap.add_argument("--sdpa-fp32", action="store_true")
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--eval-text", default="", help="also score the bake-off evaluation set on the card")
    ap.add_argument("--held-text", default="", help="also score held-out 256-token windows on the card")
    ap.add_argument("--held-windows", type=int, default=8)
    ap.add_argument("--stop-at-eos", action="store_true")
    ap.add_argument("--save-logits", default="", help="write card logits here for an offline CPU comparison")
    ap.add_argument("--whole-trace", action="store_true", help="run emb+RoPE+layers+lm_head+argmax+state++ in one trace with zero host syncs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.snap = args.snap or args.packed or DEFAULT_SNAP
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    cfg = Config(args.config or os.path.join(args.snap, "config.json"))
    if args.synthetic:
        src = SyntheticSource(cfg, args)
        items = [("synthetic", [cfg.cfg.get("bos_token_id", 1), 100, 200, 300])]
        tok = None
    else:
        tok = load_tokenizer(args.snap)
        src = PackedSource(cfg, args) if args.packed else SavedSource(cfg, args)
        items = [(n, prompt_ids(tok, p)) for n, p, _ in SUITE if n in args.prompts.split(",")]
    assert max(len(s) for _, s in items) + args.tokens <= args.max_len
    res = {"recipe": args.recipe, "device": os.environ.get("TT_VISIBLE_DEVICES"), "synthetic": args.synthetic,
           "geometry": dict(H=cfg.H, I=cfg.I, layers=cfg.nl, heads=cfg.nh, kv_heads=cfg.nkv, head_dim=cfg.hd, vocab=cfg.V),
           "tokens": args.tokens, "head_fmt": args.head_fmt, "thermal_before": check_thermal(), "samples": {}}
    if args.packed:
        res["packed"] = {k: src.meta.get(k) for k in ("repo", "recipe", "layers", "target_bpw", "calib_windows")}
        res["packed"]["body_bytes"] = sum(s["bytes"] for s in src.meta["stats"])
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=args.trace_mb << 20)
    seqs, logits = [], []
    try:
        D = LlamaDecoder(dev, cfg, src, args)
        res.update(dram_bytes=D.dram_bytes, body_bytes=D.body_bytes, head_bytes=D.head_bytes, kv_bytes=D.kv_bytes,
                   dram_total=S.dram_total(dev), checks=D.checks)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        D.forward(items[0][1][0])
        times = []
        for n, ids in items:
            D.pos = 0
            for t in ids[:-1]:
                D.forward(t, want_logits=False)
            if args.whole_trace:
                D.stepper.set_state(ids[-1], D.pos, 0)
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                for _ in range(args.tokens):
                    ttnn.execute_trace(dev, D.t_whole, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t1
                seq = D.stepper.read_out(args.tokens)
                D.pos += args.tokens
                times.extend([dt / args.tokens] * args.tokens)
                seqs.append(seq)
                logits.append(None)
            else:
                lg = D.forward(ids[-1])
                seq, lgs = [], []
                for i in range(args.tokens):
                    if not torch.isfinite(lg).all():
                        raise SystemExit("non-finite logits")
                    lgs.append(lg.to(torch.bfloat16))
                    nxt = int(lg.argmax())
                    seq.append(nxt)
                    if args.stop_at_eos and nxt in STOP:
                        break
                    if i + 1 < args.tokens:
                        t1 = time.perf_counter()
                        lg = D.forward(nxt)
                        times.append(time.perf_counter() - t1)
                seqs.append(seq)
                logits.append(torch.stack(lgs).float())
            cut = seq
            for s_ in STOP:
                if s_ in cut:
                    cut = cut[:cut.index(s_)]
            text = tok.decode(cut, clean_up_tokenization_spaces=False) if tok else ""
            res["samples"][n] = {"text": text, "ids": seq}
            print(f"[{n}] {text!r}" if tok else f"[{n}] {seq[:8]} logit_std={float(lg.std()):.3f}", flush=True)
            check_thermal()
        ms = np.array(times) * 1e3
        res.update(ms_per_token=float(ms.mean()), ms_median=float(np.median(ms)), tok_s=float(1e3 / ms.mean()))
        if args.eval_text or args.held_text:
            res["eval"] = evaluate_card(D, tok, args)
        res["breakdown_ms"] = D.breakdown()
        res["bandwidth"] = D.bandwidth
        print(json.dumps({k: res[k] for k in ("ms_per_token", "tok_s", "dram_bytes", "breakdown_ms", "bandwidth")}), flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)
    if args.save_logits:
        torch.save({n: dict(prompt=list(s), ids=seq, logits=lg.to(torch.bfloat16)) for (n, s), seq, lg in zip(items, seqs, logits)},
                   args.save_logits)
    if args.weights and not args.no_verify:
        torch.set_num_threads(os.cpu_count())
        ref = cpu_reference(src.m, args.weights, src.cpu_head, [s for _, s in items], seqs)
        agree = {}
        for (n, _), r, c, seq in zip(items, ref, logits, seqs):
            agree[n] = dict(top1=float((r.argmax(-1) == torch.tensor(seq)).float().mean()),
                            pcc=float(np.mean([pcc(a, b) for a, b in zip(c, r)])))
        res["agreement"] = agree
        print(json.dumps(agree), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
