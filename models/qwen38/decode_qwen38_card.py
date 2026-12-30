"""Resident Card 0 decoder for Qwen3.8-27B (5.5 bpw compressed projections).

All 400 body projections, lm_head, RMSNorm gammas, DeltaNet states/weights, and
gated-attention KV caches live in Card 0 DRAM. Every op in a token step runs on
Card 0 with static addresses so a whole-token trace can be captured.

usage:
  TT_VISIBLE_DEVICES=0 python models/qwen38/decode_qwen38_card.py --mode check --layers 4
  TT_VISIBLE_DEVICES=0 python models/qwen38/decode_qwen38_card.py --mode full --gen 32 --bench 64 --wiki-tokens 128 --out out/qwen38/decode_card_full.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "probes"))

import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from decode_8b_card import SharedGeometry, Staging  # noqa: E402
from decode_fused import DeviceArgmax, FlatNorm, Fused, shard_cfg  # noqa: E402
from eval_card_layout_cpu import HeadRows  # noqa: E402
from reference import PREFIX, Qwen38Ref, rms_norm  # noqa: E402

KDIR = os.path.join(HERE, "kernels")
CONV_K = os.path.join(KDIR, "qwen38_conv_dram.cpp")
ATTN_KVT_K = os.path.join(KDIR, "qwen38_attn_kv_tile.cpp")
ATTN_QP_K = os.path.join(KDIR, "qwen38_attn_q_pack.cpp")
ATTN_GO_K = os.path.join(KDIR, "qwen38_attn_gate_out.cpp")
DELTA_PREP_K = os.path.join(KDIR, "qwen38_delta_prep.cpp")
DELTA_POST_K = os.path.join(KDIR, "qwen38_delta_post.cpp")
ATTN_KV_K = os.path.join(KDIR, "qwen38_attn_kv.cpp")
ATTN_Q_K = os.path.join(KDIR, "qwen38_attn_q.cpp")

PROMPT = "The capital of France is Paris. The capital of Germany is"


def check_thermal():
    p = "/sys/class/tenstorrent/tenstorrent!0/tt_therm_trip_count"
    if os.path.exists(p):
        v = int(open(p).read().strip())
        if v != 0:
            raise SystemExit(f"Card 0 thermal trip count is {v}; stopping")


def rel(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def load_banks(packed, layer, name):
    with safe_open(os.path.join(packed, f"layer{layer}.safetensors"), "pt") as h:
        parts = [h.get_tensor(f"{name}.bank{b}").numpy() for b in range(8)]
    with safe_open(os.path.join(packed, f"layer{layer}.fmt.safetensors"), "pt") as h:
        fmt = h.get_tensor(name).numpy()
    return parts, fmt


def load_head_chunks(packed, head_chunk=32768):
    """Slice BFP8 lm_head.safetensors into head_chunk-wide 8-bank stacks without repacking."""
    path = os.path.join(packed, "lm_head.safetensors")
    kt = 5120 // 32
    tb = 1088
    col_bytes = kt * tb
    src_nt_per = 248320 // 32 // 8  # 970
    total_nt = 248320 // 32  # 7760
    nt_chunk = head_chunk // 32  # 1024
    nt_per = nt_chunk // 8  # 128
    nch = -(-total_nt // nt_chunk)  # 8
    with safe_open(path, "pt") as h:
        src_banks = [h.get_tensor(f"bank{b}").numpy() for b in range(8)]
        for c in range(nch):
            parts = []
            for b in range(8):
                buf = np.zeros((nt_per, col_bytes), np.uint8)
                for j in range(nt_per):
                    gnt = c * nt_chunk + b * nt_per + j
                    if gnt < total_nt:
                        sb, sj = divmod(gnt, src_nt_per)
                        buf[j] = src_banks[sb][sj * col_bytes:(sj + 1) * col_bytes]
                parts.append(buf.reshape(-1))
            yield parts


class Qwen38CardDecoder:
    def __init__(self, dev, src_dir, packed_dir, n_layers=64, max_len=2048, load_head=True, use_trace=True, fpu_attn=True):
        self.fpu_attn = fpu_attn
        self.dev = dev
        self.src_dir = src_dir
        self.packed_dir = packed_dir
        self.ref = Qwen38Ref(src_dir)
        self.n_layers = n_layers
        self.max_len = max_len
        self.H = 5120
        self.I = 17408
        self.V = 248320
        self.nc = 32
        self.eps = self.ref.eps
        self.base_dram = S.dram_used(dev)

        kw = dict(cpb=4, sbk=32, fp32=True, fidelity=ttnn.MathFidelity.HiFi4)
        self.g_qkv = SharedGeometry(dev, 5120, 10240, **kw)
        g0 = self.g_qkv
        self.g_z = SharedGeometry(dev, 5120, 6144, share=g0, **kw)
        self.g_out = SharedGeometry(dev, 6144, 5120, share=g0, **kw)
        self.g_q = SharedGeometry(dev, 5120, 12288, share=g0, **kw)
        self.g_kv = SharedGeometry(dev, 5120, 1024, share=g0, **kw)
        self.g_gu = SharedGeometry(dev, 5120, 17408, share=g0, **kw)
        self.g_down = SharedGeometry(dev, 17408, 5120, share=g0, **kw)

        cores = self.cores = g0.cores
        root = self.root = cores[0]
        rpc = dev.worker_core_from_logical_core(root)
        self.root_xy = rpc.x | (rpc.y << 8)
        HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED

        gsz = dev.compute_with_storage_grid_size()
        all_cores = [ttnn.CoreCoord(x, y) for y in range(gsz.y) for x in range(gsz.x)]
        self.delta_cores = all_cores[:48]
        self.delta_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.delta_cores])
        self.kv_cores = all_cores[:4]
        self.kv_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.kv_cores])
        self.q_cores = all_cores[:24]
        self.q_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.q_cores])

        # Load compressed body projections + collect small weights
        self.st = {}
        self.d_map, self.a_map = {}, {}
        d_idx = a_idx = 0
        norms = []
        conv_ws, ab_ws, dparams = [], [], []
        qkn_ws = []

        t0 = time.time()
        for i in range(n_layers):
            kind = self.ref.layer_types[i]
            with safe_open(os.path.join(packed_dir, f"layer{i}.safetensors"), "pt") as h:
                in_w = 1.0 + h.get_tensor("input_layernorm.weight").float()
                post_w = 1.0 + h.get_tensor("post_attention_layernorm.weight").float()
                norms.extend([in_w, post_w])
                if kind == "linear_attention":
                    self.d_map[i] = d_idx
                    d_idx += 1
                    cw = h.get_tensor("linear_attn.conv1d.weight").float().reshape(10240, 4)
                    conv_ws.append(cw.reshape(32, 320 * 4))
                    aw = h.get_tensor("linear_attn.in_proj_a.weight").to(torch.bfloat16)  # [48, 5120]
                    bw = h.get_tensor("linear_attn.in_proj_b.weight").to(torch.bfloat16)  # [48, 5120]
                    ab = torch.cat([aw.transpose(0, 1), bw.transpose(0, 1)], dim=1).contiguous()
                    ab_ws.append(ab)
                    al = h.get_tensor("linear_attn.A_log").float()
                    dt = h.get_tensor("linear_attn.dt_bias").float()
                    nw = h.get_tensor("linear_attn.norm.weight").float()  # [128], plain w
                    pr = torch.zeros(48, 132, dtype=torch.float32)
                    pr[:, 0] = al
                    pr[:, 1] = dt
                    pr[:, 4:] = nw[None, :]
                    dparams.append(pr)
                else:
                    self.a_map[i] = a_idx
                    a_idx += 1
                    qw = 1.0 + h.get_tensor("self_attn.q_norm.weight").float()
                    kw_ = 1.0 + h.get_tensor("self_attn.k_norm.weight").float()
                    qkn_ws.append(torch.stack([qw, kw_], dim=0))

            if kind == "linear_attention":
                projs = [
                    ("qkv", self.g_qkv, "linear_attn.in_proj_qkv.weight"),
                    ("z", self.g_z, "linear_attn.in_proj_z.weight"),
                    ("out", self.g_out, "linear_attn.out_proj.weight"),
                ]
            else:
                projs = [
                    ("q", self.g_q, "self_attn.q_proj.weight"),
                    ("k", self.g_kv, "self_attn.k_proj.weight"),
                    ("v", self.g_kv, "self_attn.v_proj.weight"),
                    ("o", self.g_out, "self_attn.o_proj.weight"),
                ]
            projs += [
                ("gate", self.g_gu, "mlp.gate_proj.weight"),
                ("up", self.g_gu, "mlp.up_proj.weight"),
                ("down", self.g_down, "mlp.down_proj.weight"),
            ]
            for tag, geo, wname in projs:
                parts, fmt = load_banks(packed_dir, i, wname)
                self.st[(i, tag)] = S.Stack(geo, [fmt], [parts])
                del parts
            if (i + 1) % 16 == 0 or i + 1 == n_layers:
                gc.collect()
                check_thermal()
                print(f"loaded layer {i+1}/{n_layers} {time.time()-t0:.1f}s dram {(S.dram_used(dev)-self.base_dram)/2**30:.2f} GiB", flush=True)

        self.n_delta = d_idx
        self.n_attn = a_idx
        self.body_bytes = S.dram_used(dev) - self.base_dram

        # Final norm + lm_head
        with safe_open(os.path.join(packed_dir, "norm.safetensors"), "pt") as h:
            fnorm = 1.0 + h.get_tensor("norm").float()
        norms.append(fnorm)

        self.load_head = load_head
        if load_head:
            self.head_chunk = 32768
            self.nch = -(-self.V // self.head_chunk)
            self.g_head = SharedGeometry(dev, 5120, self.head_chunk, share=g0, **kw)
            a_head = np.zeros((5120 // 32, self.head_chunk // 32), np.uint8)
            self.head_stacks = [S.Stack(self.g_head, [a_head], [parts]) for parts in load_head_chunks(packed_dir, self.head_chunk)]
            self.head_bytes = S.dram_used(dev) - self.base_dram - self.body_bytes
            gc.collect()
        else:
            self.head_bytes = 0

        # FlatNorm (on-device residual add + RMSNorm + broadcast to g0.a)
        self.fn = FlatNorm(g0, self.eps, True, ttnn.MathFidelity.HiFi4)
        self.fh = [self.fn.vec(), self.fn.vec()]
        self.fd = self.fn.vec()
        gs = self.fn.dram_gammas(norms)
        self.g_in, self.g_post, self.g_f = gs[0:-1:2], gs[1:-1:2], gs[-1]

        # Small DRAM state & parameter tables
        def dram_rm(t, dt):
            return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        self.fpu_ck = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )
        def dram_tile(t, dt):
            return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if self.n_delta > 0:
            self.conv_w_dram = dram_rm(torch.cat(conv_ws, dim=0), ttnn.float32)
            self.conv_h_dram = dram_rm(torch.zeros(self.n_delta * 32, 320 * 3, dtype=torch.float32), ttnn.float32)
            self.ab_w_tiles = [dram_tile(ab[None, None, :, :], ttnn.bfloat16) for ab in ab_ws]
            self.dparam_dram = dram_rm(torch.cat(dparams, dim=0), ttnn.float32)
            self._zero_S_host = ttnn.from_torch(torch.zeros(1, 48, 128, 128, dtype=torch.float32),
                                                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            self.S_tiles = [dram_tile(torch.zeros(1, 48, 128, 128, dtype=torch.float32), ttnn.float32)
                            for _ in range(self.n_delta)]
            self.x_tile = dram_tile(torch.zeros(1, 1, 32, 5120, dtype=torch.bfloat16), ttnn.bfloat16)
            self.ab_out_tile = dram_tile(torch.zeros(1, 1, 32, 96, dtype=torch.float32), ttnn.float32)
            self.q_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
            self.k_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
            self.v_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
            self.kb_tile = dram_tile(torch.zeros(1, 48, 128, 32, dtype=torch.float32), ttnn.float32)
            self.dec_tile = dram_tile(torch.zeros(1, 48, 1, 1, dtype=torch.float32), ttnn.float32)
            self.mem_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
            self.delta_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
            self.upd_tile = dram_tile(torch.zeros(1, 48, 128, 128, dtype=torch.float32), ttnn.float32)
            self.o_tile = dram_tile(torch.zeros(1, 48, 32, 128, dtype=torch.float32), ttnn.float32)
        if self.n_attn > 0:
            self.qkn_dram = dram_rm(torch.cat(qkn_ws, dim=0), ttnn.float32)
            self.kv_dram = dram_rm(torch.zeros(self.n_attn * 4 * max_len * 2, 256, dtype=torch.bfloat16), ttnn.bfloat16)
            cs = torch.zeros(max_len, 128, dtype=torch.float32)
            for p in range(max_len):
                c_, s_ = self.ref.rope(p)
                cs[p, :64] = c_
                cs[p, 64:] = s_
            self.cs_dram = dram_rm(cs, ttnn.float32)
        if self.n_attn > 0 and self.fpu_attn:
            assert max_len % 32 == 0
            def dram_tile_bf(t):
                return ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                       device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.kc_tiles = [dram_tile_bf(torch.zeros(4, 1, max_len, 256)) for _ in range(self.n_attn)]
            self.vc_tiles = [dram_tile_bf(torch.zeros(4, 1, max_len, 256)) for _ in range(self.n_attn)]
            self.qt = dram_tile_bf(torch.zeros(1, 4, 32, 256))
            self.gt = dram_tile_bf(torch.zeros(1, 4, 32, 256))
            self.sdpa_out_buf = dram_tile_bf(torch.zeros(1, 4, 32, 256))
            self.gsig = dram_tile_bf(torch.zeros(1, 4, 32, 256))
            self.gated_buf = dram_tile_bf(torch.zeros(1, 4, 32, 256))
            self.cur_pos_dram = ttnn.from_torch(torch.zeros(4, dtype=torch.int32), dtype=ttnn.int32,
                                                layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            gsz2 = dev.compute_with_storage_grid_size()
            self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=gsz2, q_chunk_size=32,
                                                 k_chunk_size=32, exp_approx_mode=False)

        self.state_bytes = S.dram_used(dev) - self.base_dram - self.body_bytes - self.head_bytes
        self.total_dram_bytes = S.dram_used(dev) - self.base_dram

        # L1 scratch & communication buffers
        def l1_rm(cs, shape, dt):
            mc = shard_cfg(cs, shape, HS)
            return ttnn.from_torch(torch.zeros(len(cs) * shape[0], shape[1], dtype=torch.float32 if dt == ttnn.float32 else (torch.int32 if dt == ttnn.uint32 else torch.bfloat16)),
                                   dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)

        self.qkv_l1 = l1_rm(cores, [1, 320], ttnn.bfloat16)
        self.conv_scr = l1_rm(cores, [1, 320 * 8 + 512], ttnn.float32)
        self.conv_root = l1_rm([root], [1, 10240], ttnn.float32)
        self.z_root = l1_rm([root], [1, 6144], ttnn.bfloat16)
        self.o_root = l1_rm([root], [1, 6144], ttnn.bfloat16)
        self.S_l1 = l1_rm(self.delta_cores, [1, 6 * 1024], ttnn.float32)
        self.misc_l1 = l1_rm(self.delta_cores, [1, 768], ttnn.float32)

        self.qg_root = l1_rm([root], [1, 12288], ttnn.bfloat16)
        self.k_root = l1_rm([root], [1, 1024], ttnn.bfloat16)
        self.v_root = l1_rm([root], [1, 1024], ttnn.bfloat16)
        self.pos_root = l1_rm([root], [1, 16], ttnn.uint32)
        self.kv_scr = l1_rm(self.kv_cores, [1, 2048], ttnn.float32)
        self.q_scr = l1_rm(self.q_cores, [1, 6144], ttnn.float32)
        if self.n_attn > 0 and self.fpu_attn:
            self.qp_scr = l1_rm(self.kv_cores, [1, 16384], ttnn.float32)   # 160 KiB
            self.go_scr = l1_rm(self.kv_cores, [1, 5120], ttnn.float32)   # 144 KiB

        # MLP tile buffers on 32 cores (544 <= 1024 per core)
        dmc = shard_cfg(cores, [32, 32])
        self.gate_b = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * self.nc), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dmc)
        self.up_b = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * self.nc), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dmc)
        self.act_b = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * self.nc), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dmc)

        # Fused matmul wrappers
        def scatter_root(base):
            nb = self.H // self.nc * 2
            return [[(0, root, c * nb, nb, base)] for c in range(self.nc)]

        self.f_qkv = Fused(self.g_qkv, None, [[(0, cores[c], 0, 640, 0)] for c in range(self.nc)])
        self.f_z = Fused(self.g_z, None, [[(0, root, c * 384, 384, 0)] for c in range(self.nc)])
        self.f_out = Fused(self.g_out, [[(0, root, 0, 12288, 0)]] + [[] for _ in range(self.nc - 1)], scatter_root(1), broadcast=True)
        self.f_q = Fused(self.g_q, None, [[(0, root, c * 768, 768, 0)] for c in range(self.nc)])
        self.f_kv = Fused(self.g_kv, None, [[(0, root, c * 64, 64, 0)] for c in range(self.nc)])
        nb_i = (self.I // self.nc) * 2  # 1088
        self.f_gu = Fused(self.g_gu, None, [[(0, cores[c], 0, nb_i, 0)] for c in range(self.nc)])
        self.f_down = Fused(self.g_down, [[(j * nb_i, cores[j], 0, nb_i, 0) for j in range(self.nc)] for _ in cores], scatter_root(1))

        if load_head:
            per_h = self.head_chunk // self.nc  # 1024
            lmc = shard_cfg(cores, [1, per_h * self.nch])
            self.logits_t = ttnn.from_torch(torch.zeros(1, per_h * self.nch * self.nc), dtype=ttnn.bfloat16,
                                            layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=lmc)
            self.f_head = [Fused(self.g_head, None, [[(0, cores[c], ch * per_h * 2, per_h * 2, 0)] for c in range(self.nc)]) for ch in range(self.nch)]
            self.s_logits = Staging(self.logits_t)
            self.d_argmax = DeviceArgmax(self.g_head, self.nch, per_h, self.V)
            self.arg_h = ttnn.from_torch(torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        self.s_h = Staging(self.fh[0])
        self.pos_h_buf = torch.zeros(1, 16, dtype=torch.int32)
        self.prog_cache = {}
        self._build_custom_progs()

        # Host embedding reader (card-layout BFP8)
        emb_shape = tuple(self.ref.W.get(PREFIX + "embed_tokens.weight", torch.bfloat16).shape)
        self.emb_reader = HeadRows(os.path.join(packed_dir, "embed.safetensors"), emb_shape)
        self.emb_cache = {}
        self.pos = 0
        self.tid_full = None
        self.tid_argmax = None
        if use_trace:
            self.capture_traces()

    def _build_custom_progs(self):
        self.conv_progs = {}
        self.delta_prep_progs = {}
        self.delta_post_progs = {}
        self.akv_progs = {}
        self.aq_progs = {}

        ra_conv = ttnn.RuntimeArgs()
        for c, core in enumerate(self.cores):
            ra_conv[core.x][core.y] = [c]
        for d_li in range(self.n_delta):
            k = ttnn.KernelDescriptor(
                kernel_source=CONV_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.g_qkv.grid, compile_time_args=[], runtime_args=ra_conv,
                common_runtime_args=[
                    self.qkv_l1.buffer_address(), self.conv_w_dram.buffer_address(), self.conv_h_dram.buffer_address(),
                    self.conv_scr.buffer_address(), self.conv_root.buffer_address(), self.root_xy, d_li,
                    self.g_qkv.a.buffer_address(), self.x_tile.buffer_address(),
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            self.conv_progs[d_li] = ttnn.ProgramDescriptor(kernels=[k], cbs=[], semaphores=[])

        ra_delta = ttnn.RuntimeArgs()
        for h, core in enumerate(self.delta_cores):
            ra_delta[core.x][core.y] = [h]
        for d_li in range(self.n_delta):
            kp = ttnn.KernelDescriptor(
                kernel_source=DELTA_PREP_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.delta_grid, compile_time_args=[], runtime_args=ra_delta,
                common_runtime_args=[
                    self.ab_out_tile.buffer_address(), self.dparam_dram.buffer_address(),
                    self.conv_root.buffer_address(),
                    self.q_tile.buffer_address(), self.k_tile.buffer_address(), self.v_tile.buffer_address(),
                    self.kb_tile.buffer_address(), self.dec_tile.buffer_address(),
                    self.S_l1.buffer_address(), self.misc_l1.buffer_address(), self.root_xy, d_li,
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            self.delta_prep_progs[d_li] = ttnn.ProgramDescriptor(kernels=[kp], cbs=[], semaphores=[])
            ko = ttnn.KernelDescriptor(
                kernel_source=DELTA_POST_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.delta_grid, compile_time_args=[], runtime_args=ra_delta,
                common_runtime_args=[
                    self.o_tile.buffer_address(), self.dparam_dram.buffer_address(),
                    self.z_root.buffer_address(), self.o_root.buffer_address(),
                    self.S_l1.buffer_address(), self.misc_l1.buffer_address(), self.root_xy, d_li,
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            self.delta_post_progs[d_li] = ttnn.ProgramDescriptor(kernels=[ko], cbs=[], semaphores=[])

        if self.n_attn > 0 and self.fpu_attn:
            self.akvt_progs, self.aqp_progs, self.ago_progs = {}, {}, {}
            root_grid = ttnn.CoreRangeSet([ttnn.CoreRange(self.root, self.root)])
            ra_grp = ttnn.RuntimeArgs()
            for kvh, core in enumerate(self.kv_cores):
                ra_grp[core.x][core.y] = [kvh]
            ra_kv4 = ttnn.RuntimeArgs()
            for kvh, core in enumerate(self.kv_cores):
                ra_kv4[core.x][core.y] = [kvh]
            for a_li in range(self.n_attn):
                kk = ttnn.KernelDescriptor(
                    kernel_source=ATTN_KVT_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.kv_grid, compile_time_args=[], runtime_args=ra_kv4,
                    common_runtime_args=[
                        self.kc_tiles[a_li].buffer_address(), self.vc_tiles[a_li].buffer_address(),
                        self.cs_dram.buffer_address(), self.qkn_dram.buffer_address(),
                        self.k_root.buffer_address(), self.v_root.buffer_address(), self.pos_root.buffer_address(),
                        self.kv_scr.buffer_address(), self.root_xy, a_li, self.max_len,
                    ],
                    config=ttnn.ReaderConfigDescriptor(),
                )
                self.akvt_progs[a_li] = ttnn.ProgramDescriptor(kernels=[kk], cbs=[], semaphores=[])
                kq = ttnn.KernelDescriptor(
                    kernel_source=ATTN_QP_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.kv_grid, compile_time_args=[], runtime_args=ra_grp,
                    common_runtime_args=[
                        self.qg_root.buffer_address(), self.qkn_dram.buffer_address(), self.cs_dram.buffer_address(),
                        self.pos_root.buffer_address(), self.qt.buffer_address(), self.gt.buffer_address(),
                        self.qp_scr.buffer_address(), self.root_xy, a_li,
                    ],
                    config=ttnn.ReaderConfigDescriptor(),
                )
                self.aqp_progs[a_li] = ttnn.ProgramDescriptor(kernels=[kq], cbs=[], semaphores=[])
                kg = ttnn.KernelDescriptor(
                    kernel_source=ATTN_GO_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.kv_grid, compile_time_args=[], runtime_args=ra_grp,
                    common_runtime_args=[
                        self.gated_buf.buffer_address(), self.o_root.buffer_address(),
                        self.go_scr.buffer_address(), self.root_xy,
                    ],
                    config=ttnn.ReaderConfigDescriptor(),
                )
                self.ago_progs[a_li] = ttnn.ProgramDescriptor(kernels=[kg], cbs=[], semaphores=[])

        ra_kv = ttnn.RuntimeArgs()
        for kvh, core in enumerate(self.kv_cores):
            ra_kv[core.x][core.y] = [kvh]
        ra_q = ttnn.RuntimeArgs()
        for qh, core in enumerate(self.q_cores):
            ra_q[core.x][core.y] = [qh]
        for a_li in range(self.n_attn):
            k1 = ttnn.KernelDescriptor(
                kernel_source=ATTN_KV_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.kv_grid, compile_time_args=[], runtime_args=ra_kv,
                common_runtime_args=[
                    self.kv_dram.buffer_address(), self.cs_dram.buffer_address(), self.qkn_dram.buffer_address(),
                    self.k_root.buffer_address(), self.v_root.buffer_address(), self.pos_root.buffer_address(),
                    self.kv_scr.buffer_address(), self.root_xy, a_li, self.max_len,
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            self.akv_progs[a_li] = ttnn.ProgramDescriptor(kernels=[k1], cbs=[], semaphores=[])
            k2 = ttnn.KernelDescriptor(
                kernel_source=ATTN_Q_K, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.q_grid, compile_time_args=[], runtime_args=ra_q,
                common_runtime_args=[
                    self.kv_dram.buffer_address(), self.cs_dram.buffer_address(), self.qkn_dram.buffer_address(),
                    self.qg_root.buffer_address(), self.o_root.buffer_address(), self.pos_root.buffer_address(),
                    self.q_scr.buffer_address(), self.root_xy, a_li, self.max_len,
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            self.aq_progs[a_li] = ttnn.ProgramDescriptor(kernels=[k2], cbs=[], semaphores=[])

    def layer(self, li):
        h0, h1 = self.fh
        if li == 0:
            self.fn(h0, self.g_in[0])
        else:
            self.fn(h1, self.g_in[li], self.fd, h0)

        if self.ref.layer_types[li] == "linear_attention":
            d_li = self.d_map[li]
            self.f_qkv(self.st[(li, "qkv")], 0, self.qkv_l1)
            self.f_z(self.st[(li, "z")], 0, self.z_root)
            ttnn.generic_op([self.qkv_l1, self.conv_w_dram, self.conv_h_dram, self.conv_scr, self.conv_root,
                             self.g_qkv.a, self.x_tile], self.conv_progs[d_li])
            ttnn.matmul(self.x_tile, self.ab_w_tiles[d_li], compute_kernel_config=self.fpu_ck,
                        optional_output_tensor=self.ab_out_tile)
            ttnn.generic_op([self.ab_out_tile, self.dparam_dram, self.conv_root,
                             self.q_tile, self.k_tile, self.v_tile, self.kb_tile, self.dec_tile,
                             self.S_l1, self.misc_l1], self.delta_prep_progs[d_li])
            S_t = self.S_tiles[d_li]
            ttnn.mul(S_t, self.dec_tile, output_tensor=S_t)
            ttnn.matmul(self.k_tile, S_t, compute_kernel_config=self.fpu_ck, optional_output_tensor=self.mem_tile)
            ttnn.sub(self.v_tile, self.mem_tile, output_tensor=self.delta_tile)
            ttnn.matmul(self.kb_tile, self.delta_tile, compute_kernel_config=self.fpu_ck, optional_output_tensor=self.upd_tile)
            ttnn.add(S_t, self.upd_tile, output_tensor=S_t)
            ttnn.matmul(self.q_tile, S_t, compute_kernel_config=self.fpu_ck, optional_output_tensor=self.o_tile)
            ttnn.generic_op([self.o_tile, self.dparam_dram, self.z_root, self.o_root,
                             self.S_l1, self.misc_l1], self.delta_post_progs[d_li])
            self.f_out(self.st[(li, "out")], 0, self.o_root, self.fd)
        else:
            a_li = self.a_map[li]
            self.f_q(self.st[(li, "q")], 0, self.qg_root)
            self.f_kv(self.st[(li, "k")], 0, self.k_root)
            self.f_kv(self.st[(li, "v")], 0, self.v_root)
            if self.fpu_attn:
                ttnn.generic_op([self.kc_tiles[a_li], self.vc_tiles[a_li], self.cs_dram, self.qkn_dram,
                                 self.k_root, self.v_root, self.pos_root, self.kv_scr], self.akvt_progs[a_li])
                ttnn.generic_op([self.qg_root, self.qkn_dram, self.cs_dram, self.pos_root, self.qt, self.gt,
                                 self.qp_scr], self.aqp_progs[a_li])
                sdpa_new = ttnn.transformer.scaled_dot_product_attention_decode(
                    self.qt, self.kc_tiles[a_li], self.vc_tiles[a_li], is_causal=True,
                    cur_pos_tensor=self.cur_pos_dram, scale=1.0 / 16.0, program_config=self.sdpa_pc,
                    compute_kernel_config=self.fpu_ck)
                ttnn.sigmoid(self.gt, output_tensor=self.gsig)
                ttnn.multiply(sdpa_new, self.gsig, output_tensor=self.gated_buf)
                ttnn.generic_op([self.gated_buf, self.o_root, self.go_scr], self.ago_progs[a_li])
            else:
                ttnn.generic_op([self.kv_dram, self.cs_dram, self.qkn_dram, self.k_root, self.v_root,
                                 self.pos_root, self.kv_scr], self.akv_progs[a_li])
                ttnn.generic_op([self.kv_dram, self.cs_dram, self.qkn_dram, self.qg_root, self.o_root,
                                 self.pos_root, self.q_scr], self.aq_progs[a_li])
            self.f_out(self.st[(li, "o")], 0, self.o_root, self.fd)

        self.fn(h0, self.g_post[li], self.fd, h1)
        self.f_gu(self.st[(li, "gate")], 0, self.gate_b)
        self.f_gu(self.st[(li, "up")], 0, self.up_b)
        ttnn.mul(self.gate_b, self.up_b, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=self.act_b)
        self.f_down(self.st[(li, "down")], 0, self.act_b, self.fd)

    def full(self):
        for li in range(self.n_layers):
            self.layer(li)
        if self.load_head:
            h0, h1 = self.fh
            self.fn(h1, self.g_f, self.fd, h0)
            for ch, f in enumerate(self.f_head):
                f(self.head_stacks[ch], 0, self.logits_t)

    def full_argmax(self):
        self.full()
        self.d_argmax(self.logits_t)

    def reset(self):
        self.pos = 0
        if self.n_delta > 0:
            z_ch = ttnn.from_torch(torch.zeros(self.n_delta * 32, 320 * 3, dtype=torch.float32),
                                   dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(z_ch, self.conv_h_dram)
            for S_t in self.S_tiles:
                ttnn.copy_host_to_device_tensor(self._zero_S_host, S_t)
        ttnn.synchronize_device(self.dev)

    def capture_traces(self):
        self.reset()
        self._load_vec(torch.zeros(self.H, dtype=torch.bfloat16), 0)
        # Warmup eager once to compile all kernels
        if self.load_head:
            self.full_argmax()
        else:
            self.full()
        ttnn.synchronize_device(self.dev)
        self.reset()

        self.tid_full = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.full()
        ttnn.end_trace_capture(self.dev, self.tid_full, cq_id=0)

        if self.load_head:
            self.tid_argmax = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self.full_argmax()
            ttnn.end_trace_capture(self.dev, self.tid_argmax, cq_id=0)
        ttnn.synchronize_device(self.dev)
        self.reset()

    def emb_vec(self, tok):
        v = self.emb_cache.get(tok)
        if v is None:
            v = torch.from_numpy(self.emb_reader.rows([tok])[0].copy()).to(torch.bfloat16)
            self.emb_cache[tok] = v
        return v

    def _load_vec(self, vec_bf16, pos):
        self.s_h.v.copy_(vec_bf16)
        self.s_h.send()
        self.pos_h_buf[0, 0] = int(pos)
        ph = ttnn.from_torch(self.pos_h_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(ph, self.pos_root)
        if self.n_attn > 0 and self.fpu_attn:
            pc_ = ttnn.from_torch(self.pos_h_buf[:, :1].expand(4, 1).contiguous().reshape(4), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(pc_, self.cur_pos_dram)

    def read_hidden(self):
        # After layer(n_layers-1), h = h1 + fd
        h1 = ttnn.to_torch(self.fh[1]).float().reshape(-1)[: self.H]
        fd = ttnn.to_torch(self.fd).float().reshape(-1)[: self.H]
        return h1 + fd

    def read_logits(self):
        v = self.s_logits.recv().view(self.nc, self.nch, -1)
        return v.transpose(0, 1).reshape(-1)[: self.V].float()

    def step(self, tok, want_logits=True, use_trace=True):
        self._load_vec(self.emb_vec(tok), self.pos)
        if use_trace and self.tid_full is not None:
            ttnn.execute_trace(self.dev, self.tid_full, cq_id=0, blocking=not want_logits)
        else:
            self.full()
            if not want_logits:
                ttnn.synchronize_device(self.dev)
        self.pos += 1
        return self.read_logits() if (want_logits and self.load_head) else None

    def step_argmax(self, tok, use_trace=True):
        self._load_vec(self.emb_vec(tok), self.pos)
        if use_trace and self.tid_argmax is not None:
            ttnn.execute_trace(self.dev, self.tid_argmax, cq_id=0, blocking=False)
        else:
            self.full_argmax()
        ttnn.copy_device_to_host_tensor(self.d_argmax.out, self.arg_h)
        self.pos += 1
        return int(ttnn.to_torch(self.arg_h).reshape(-1)[0].item())


def run_check_4(args):
    from transformers import AutoTokenizer
    from test_layer_card import load_layer

    tok = AutoTokenizer.from_pretrained(args.src)
    ids = tok(PROMPT)["input_ids"]
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        D = Qwen38CardDecoder(dev, args.src, args.packed, n_layers=args.layers, max_len=256,
                              load_head=False, use_trace=True)
        # Reference on same card-layout weights
        xs = torch.stack([D.emb_vec(t).float() for t in ids])
        for i in range(args.layers):
            w = load_layer(args.packed, i, D.ref)
            st = D.ref.new_state()[i]
            xs = torch.stack([D.ref.layer_step(xs[t], i, w, st, t) for t in range(len(ids))])
            del w

        # Eager
        D.reset()
        got_eager = []
        for t in ids:
            D.step(t, want_logits=False, use_trace=False)
            got_eager.append(D.read_hidden())
        got_eager = torch.stack(got_eager)
        errs_e = [rel(got_eager[i].numpy(), xs[i].numpy()) for i in range(len(ids))]

        # Traced
        D.reset()
        got_trace = []
        for t in ids:
            D.step(t, want_logits=False, use_trace=True)
            got_trace.append(D.read_hidden())
        got_trace = torch.stack(got_trace)
        errs_t = [rel(got_trace[i].numpy(), xs[i].numpy()) for i in range(len(ids))]
        trace_diff = float((got_eager - got_trace).abs().max().item())

        res = dict(
            layers=args.layers, tokens=len(ids),
            eager_mean_rel=float(np.mean(errs_e)), eager_max_rel=max(errs_e),
            trace_mean_rel=float(np.mean(errs_t)), trace_max_rel=max(errs_t),
            eager_vs_trace_max_abs=trace_diff,
            dram_used_gib=D.total_dram_bytes / 2**30,
        )
        print(json.dumps(res, indent=1), flush=True)
        if args.out:
            json.dump(res, open(args.out, "w"), indent=1)
    finally:
        ttnn.close_mesh_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "weights/qwen38_27b_src"))
    ap.add_argument("--packed", default=os.path.join(ROOT, "weights/qwen38_27b_55bpw_card"))
    ap.add_argument("--mode", choices=["check", "full"], default="check")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--bench", type=int, default=64)
    ap.add_argument("--wiki", default=os.path.join(ROOT, "data/wiki_test.txt"))
    ap.add_argument("--wiki-tokens", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    check_thermal()
    if a.mode == "check":
        run_check_4(a)
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    ids = tok(PROMPT)["input_ids"]
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
    try:
        D = Qwen38CardDecoder(dev, a.src, a.packed, n_layers=64, max_len=a.max_len,
                              load_head=True, use_trace=True)
        res = dict(
            dram_body_gib=D.body_bytes / 2**30,
            dram_head_gib=D.head_bytes / 2**30,
            dram_state_gib=D.state_bytes / 2**30,
            dram_total_used_gib=D.total_dram_bytes / 2**30,
            dram_card_total_gib=S.dram_total(dev) / 2**30,
        )
        print("DRAM", json.dumps(res), flush=True)

        # 1. Greedy decode (32+ tokens) — eager vs traced check
        D.reset()
        for t in ids[:-1]:
            D.step(t, want_logits=False, use_trace=True)
        logits_last = D.step(ids[-1], want_logits=True, use_trace=True)
        nxt = int(logits_last.argmax())
        gen_traced = [nxt]
        for _ in range(a.gen - 1):
            nxt = D.step_argmax(nxt, use_trace=True)
            gen_traced.append(nxt)
        res["prompt"] = PROMPT
        res["gen_tokens"] = a.gen
        res["traced_ids"] = gen_traced
        res["traced_text"] = tok.decode(gen_traced)
        print("TRACED_GEN:", repr(res["traced_text"]), flush=True)

        # Verify eager matches traced on first 8 tokens
        D.reset()
        for t in ids[:-1]:
            D.step(t, want_logits=False, use_trace=False)
        nxt_e = int(D.step(ids[-1], want_logits=True, use_trace=False).argmax())
        gen_eager = [nxt_e]
        for _ in range(7):
            nxt_e = D.step_argmax(nxt_e, use_trace=False)
            gen_eager.append(nxt_e)
        res["eager_matches_traced_8"] = (gen_eager == gen_traced[:8])
        print("EAGER_VS_TRACED_8:", res["eager_matches_traced_8"], flush=True)

        # 2. Benchmark M=1 decode (eager and traced) over >= 64 tokens
        D.reset()
        # Warmup 4 tokens
        t_cur = ids[0]
        for _ in range(4):
            t_cur = D.step_argmax(t_cur, use_trace=False)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        n_eager = 16
        for _ in range(n_eager):
            t_cur = D.step_argmax(t_cur, use_trace=False)
        ttnn.synchronize_device(dev)
        dt_eager = time.perf_counter() - t0
        res["eager_bench_tokens"] = n_eager
        res["eager_tok_s"] = round(n_eager / dt_eager, 3)
        res["eager_ms_per_tok"] = round(dt_eager / n_eager * 1e3, 2)

        D.reset()
        t_cur = ids[0]
        for _ in range(4):
            t_cur = D.step_argmax(t_cur, use_trace=True)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(a.bench):
            t_cur = D.step_argmax(t_cur, use_trace=True)
        ttnn.synchronize_device(dev)
        dt_traced = time.perf_counter() - t0
        res["traced_bench_tokens"] = a.bench
        res["traced_tok_s"] = round(a.bench / dt_traced, 3)
        res["traced_ms_per_tok"] = round(dt_traced / a.bench * 1e3, 2)
        print("BENCH", res["eager_tok_s"], "eager,", res["traced_tok_s"], "traced tok/s", flush=True)
        check_thermal()

        # 3. WikiText PPL sanity check (128 tokens)
        if a.wiki and os.path.exists(a.wiki):
            wiki_ids = tok(open(a.wiki).read())["input_ids"][: a.wiki_tokens]
            D.reset()
            t0 = time.perf_counter()
            all_l = []
            for tok_id in wiki_ids:
                all_l.append(D.step(tok_id, want_logits=True, use_trace=True))
            L = torch.stack(all_l)
            tgt = torch.tensor(wiki_ids[1:], dtype=torch.long)
            loss = F.cross_entropy(L[:-1].float(), tgt).item()
            res["wiki_tokens"] = len(wiki_ids)
            res["wiki_ppl_card"] = float(math.exp(loss))
            res["wiki_s"] = round(time.perf_counter() - t0, 2)
            print("WIKI_PPL_CARD:", res["wiki_ppl_card"], "in", res["wiki_s"], "s", flush=True)

        res["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        check_thermal()
        print(json.dumps(res, indent=1), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
