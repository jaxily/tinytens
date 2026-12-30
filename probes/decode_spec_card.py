"""Speculative decoding on one Blackhole card: 8B r5_cal draft + 70B M=4 batched verify.

Uses the same compressed DRAM streaming matmul kernel with Tile([M, 32]) inputs (M=4)
so all M tokens share a single DRAM weight read per layer.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bakeoff_8b import DEFAULT_SNAP, SUITE, build_eval, chat_ids  # noqa: E402
from bfp import FMT_INDEX, pcc  # noqa: E402
from decode_8b_card import (  # noqa: E402
    GROUPS, STOP, Staging, capture, check_thermal, fuse, shard_cfg, thermal, tile_off, trace_ms,
)
from decode_fused import FlatNorm, Fused  # noqa: E402
from decode_llama_card import (  # noqa: E402
    Config, HeadStack, LlamaDecoder, PackedSource, SavedSource, load_tokenizer, reference,
)


class MultiRowSharedGeometry(S.Geometry):
    """Multi-row (M=1,2,4) compressed matmul geometry sharing cb1 and (when K matches) a."""

    def __init__(self, dev, K, N, M=4, share=None, cpb=4, sbk=32, split=1, fp32=True, fidelity=None):
        self.M = M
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
        self.fmt_off = S.align(64 + 4 * self.nit)
        self.meta_bytes = S.align(self.fmt_off + 4 * self.per_n * self.kt)
        tile = ttnn.Tile([M, 32])
        nc = len(self.cores)
        amc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR))
        ow = N * split
        omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.grid, [M, ow // nc], ttnn.ShardOrientation.ROW_MAJOR))
        self.amc = amc
        self.tile = tile
        if share is not None and share.K == K and getattr(share, "M", 1) == M:
            self.a = share.a
        else:
            self.a = ttnn.from_torch(torch.zeros(nc * M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev, memory_config=amc, tile=tile)
        self.o = ttnn.from_torch(torch.zeros(M, ow), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=omc, tile=tile)
        if share is not None:
            self.cb1 = share.cb1
        else:
            cbw = sbk * 3 * 32
            cmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(self.grid, [32, cbw], ttnn.ShardOrientation.ROW_MAJOR))
            self.cb1 = ttnn.from_torch(torch.zeros(1, 1, 32, cbw * nc), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                       device=dev, memory_config=cmc, tile=ttnn.Tile([32, 32]))
        if share is not None and share.scratch.padded_shape[-1] >= self.meta_bytes:
            self.scratch = share.scratch
        else:
            sz = max(self.meta_bytes, 65536)
            smc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(self.grid, [1, sz], ttnn.ShardOrientation.ROW_MAJOR))
            self.scratch = ttnn.from_torch(torch.zeros(nc, sz, dtype=torch.uint8), dtype=ttnn.uint8,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=smc)
        self.ring = False

    def set_input(self, x):
        host = ttnn.from_torch(x.float().repeat(len(self.cores), 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               memory_config=self.amc, tile=self.tile)
        ttnn.copy_host_to_device_tensor(host, self.a)

    def output(self):
        return ttnn.to_torch(self.o).float()


class MultiRowLlamaDecoder:
    """Llama decoder verifying M tokens in parallel per DRAM weight read."""

    def __init__(self, dev, cfg, src, args, M=4, share_cb1=None, hc=(0, 0), vc=(1, 0), defer_capture=False):
        self.dev, self.cfg, self.args, self.M = dev, cfg, args, M
        H, hd = cfg.H, cfg.hd
        nc = self.nc = 8 * args.cpb
        kw = dict(M=M, cpb=args.cpb, sbk=args.sbk, fp32=True)
        self.base = S.dram_used(dev)
        self.geo, self.st, self.checks = {}, {}, []
        first = None
        for name, projs in GROUPS.items():
            K = cfg.dims[projs[0]][0]
            N = sum(cfg.dims[p][1] for p in projs)
            g = MultiRowSharedGeometry(dev, K, N, share=first or share_cb1, **kw)
            g.ring = args.ring
            first = first or g
            self.geo[name] = g
            x = torch.randn(M, K).to(torch.bfloat16)
            self.st[name] = [None] * cfg.nl
            t0 = time.time()
            step = args.chunk if args.packed else cfg.nl
            for c0 in range(0, cfg.nl, step):
                span = list(range(c0, min(c0 + step, cfg.nl)))
                A = [fuse([src.assign(li, p) for p in projs], nc) for li in span]
                ref = {}

                def it():
                    for li in span:
                        parts, enc = src.packed(li, projs, nc)
                        if enc is not None and li == 0:
                            ref[li] = torch.stack([reference(x[r].float(), enc) for r in range(M)])
                        yield parts
                st = S.Stack(g, A, it())
                for j, li in enumerate(span):
                    self.st[name][li] = (st, j)
                for li, r in ref.items():
                    g.set_input(x)
                    chk = Fused(g)
                    chk(st, li - c0)
                    y = g.output()
                    min_pcc = min(pcc(y[row], r[row]) for row in range(M))
                    c = dict(group=name, layer=li, min_pcc=min_pcc)
                    self.checks.append(c)
                    ttnn.deallocate(chk.tab)
                    if not min_pcc > 0.999:
                        raise SystemExit(f"bad multi-row matmul output {c}")
                gc.collect()
            print(f"[M={M}] {name} loaded {time.time() - t0:.1f}s dram={S.dram_used(dev) - self.base}", flush=True)
            check_thermal()
        self.body_bytes = S.dram_used(dev) - self.base

        emb, fnorm, head = src.tables()
        self.emb = emb
        self.head_chunk = args.head_chunk
        nch = -(-cfg.V // self.head_chunk)
        gh = self.ghead = MultiRowSharedGeometry(dev, H, self.head_chunk, share=first, **kw)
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
        del head
        gc.collect()
        self.head_bytes = S.dram_used(dev) - self.base - self.body_bytes

        def zeros(shape, mc, lay=ttnn.TILE_LAYOUT, dt=ttnn.bfloat16):
            return ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)

        g0 = self.geo["qkv"]
        cores = g0.cores
        root = cores[0]
        self.fn = FlatNorm(g0, cfg.eps, True, ttnn.MathFidelity.HiFi4)
        self.fh = [[self.fn.vec() for _ in range(M)], [self.fn.vec() for _ in range(M)]]
        self.fd = [self.fn.vec() for _ in range(M)]
        nw = [w for li in range(cfg.nl) for w in src.norms(li)] + [fnorm]
        gs = self.fn.dram_gammas(nw)
        self.g_in, self.g_post, self.g_f = gs[0:-1:2], gs[1:-1:2], gs[-1]

        HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        self.hc, self.vc = ttnn.CoreCoord(*hc), ttnn.CoreCoord(*vc)
        qrows = -(-cfg.nh // 32) * 32
        qmc = shard_cfg([self.hc], [qrows, hd], HS)
        kmc = shard_cfg([self.hc], [32, hd], HS)
        vmc = shard_cfg([self.vc], [32, hd], HS)
        self.q = [zeros((1, 1, cfg.nh, hd), qmc) for _ in range(M)]
        self.k = [zeros((1, 1, cfg.nkv, hd), kmc) for _ in range(M)]
        self.v = [zeros((1, 1, cfg.nkv, hd), vmc) for _ in range(M)]
        self.cos_t = [zeros((1, 1, 1, hd), kmc) for _ in range(M)]
        self.sin_t = [zeros((1, 1, 1, hd), kmc) for _ in range(M)]

        per_i = cfg.I // nc
        assert per_i <= 1024, "raise --cpb so each core's gate slice fits one tile"
        dmc = shard_cfg(cores, [32 * M, 32])
        self.gate = zeros((1, 1, 32 * M, 32 * nc), dmc)
        self.up = zeros((1, 1, 32 * M, 32 * nc), dmc)
        self.act = zeros((1, 1, 32 * M, 32 * nc), dmc)

        L = self.L = args.max_len
        kdt = ttnn.bfloat8_b if args.kv_bfp8 else ttnn.bfloat16
        self.kv = [(zeros((1, cfg.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG, dt=kdt),
                    zeros((1, cfg.nkv, L, hd), ttnn.DRAM_MEMORY_CONFIG, dt=kdt)) for _ in range(cfg.nl)]
        self.kv_bytes = S.dram_used(dev) - self.base - self.body_bytes - self.head_bytes
        self.pos_t = [ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=dev) for _ in range(M)]
        self.pos_h = [ttnn.from_torch(torch.tensor([i], dtype=torch.int32), dtype=ttnn.int32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT) for i in range(L)]
        self.spc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 1),
                                          q_chunk_size=32, k_chunk_size=min(32, L), exp_approx_mode=False)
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

        def scatter_fd(base0):
            n_h = H // nc // 16
            out = []
            for c in range(nc):
                e = []
                for j in range(n_h):
                    ro = (c * n_h + j) * 32
                    for r in range(M):
                        e.append(((j * M + r) * 32, root, ro, 32, base0 + r))
                out.append(e)
            return out

        qkv = []
        for c in range(nc):
            e, j_half = [], 0
            for b_grp, (p, core) in enumerate((("q_proj", self.hc), ("k_proj", self.hc), ("v_proj", self.vc))):
                n = cfg.dims[p][1] // nc // 16
                for j in range(n):
                    loc = hloc(c * n + j, core)
                    for r in range(M):
                        e.append(((j_half * M + r) * 32, *loc, 32, b_grp * M + r))
                    j_half += 1
            qkv.append(e)
        self.f_qkv = Fused(g0, None, qkv)

        att = []
        for i in range(cfg.qw // 16):
            pg = page(i)
            for r in range(M):
                att.append(((i * M + r) * 32, *pg, 32, r))
        per = len(att) // nc
        assert per * nc == len(att)
        self.f_o = Fused(self.geo["o"], [att[c * per:(c + 1) * per] for c in range(nc)], scatter_fd(M), split_gather=True)

        n_i = per_i // 16
        gu_outs = []
        for c in range(nc):
            e = []
            for j in range(n_i):
                for r in range(M):
                    e.append(((j * M + r) * 32, cores[c], r * 2048 + j * 32, 32, 0))
            for j in range(n_i):
                for r in range(M):
                    e.append((((n_i + j) * M + r) * 32, cores[c], r * 2048 + j * 32, 32, 1))
            gu_outs.append(e)
        self.f_gu = Fused(self.geo["gu"], None, gu_outs)

        dn_ins = []
        for c in range(nc):
            e = []
            for j in range(n_i):
                for r in range(M):
                    e.append((((c * n_i + j) * M + r) * 32, cores[c], r * 2048 + j * 32, 32, 0))
            dn_ins.append(e)
        self.f_dn = Fused(self.geo["down"], dn_ins, scatter_fd(1), split_gather=True)

        per_h = self.head_chunk // nc
        n_hc = per_h // 16
        lmc = shard_cfg(cores, [1, per_h * nch])
        self.logits_t = [zeros((1, per_h * nch * nc), lmc, lay=ttnn.ROW_MAJOR_LAYOUT) for _ in range(M)]
        self.f_head = []
        for i in range(nch):
            he = []
            for c in range(nc):
                e = []
                for j in range(n_hc):
                    ro = (i * per_h + j * 16) * 2
                    for r in range(M):
                        e.append(((j * M + r) * 32, cores[c], ro, 32, r))
                he.append(e)
            self.f_head.append(Fused(gh, None, he))

        self.s_logits = [Staging(t) for t in self.logits_t]
        self.s_h = [Staging(t) for t in self.fh[0]]
        self.s_cos = [Staging(t) for t in self.cos_t]
        self.s_sin = [Staging(t) for t in self.sin_t]
        self.r_idx = torch.from_numpy(np.concatenate([hloc(i, self.hc)[1] // 2 + np.arange(16) for i in range(hd // 16)]))
        c_t, s_t = cfg.rope(L)
        self.cos, self.sin = c_t.to(torch.bfloat16), s_t.to(torch.bfloat16)
        self.pos = 0
        self.dram_bytes = S.dram_used(dev) - self.base
        self.t_full = None if defer_capture else capture(dev, self.full)

    def norm_all(self, h_list, gamma, d_list=None, h2_list=None):
        if self.M == 1:
            self.fn(h_list[0], gamma, d_list[0] if d_list is not None else None, h2_list[0] if h2_list is not None else None)
            return
        for r in range(self.M):
            g_arg = gamma if r == 0 else self.fn.gstage
            d = d_list[r] if d_list is not None else None
            h2 = h2_list[r] if h2_list is not None else None
            self.fn(h_list[r], g_arg, d, h2, row=r, bcast=(r == self.M - 1))

    def rope(self, x, r):
        return ttnn.experimental.rotary_embedding_hf(x, self.cos_t[r], self.sin_t[r], is_decode_mode=True, compute_kernel_config=self.rck)

    def layer(self, li):
        h0, h1 = self.fh
        kc, vc = self.kv[li]
        if li == 0:
            self.norm_all(h0, self.g_in[0])
        else:
            self.norm_all(h1, self.g_in[li], self.fd, h0)
        self.f_qkv(*self.st["qkv"][li], *self.q, *self.k, *self.v)
        a_list = []
        for r in range(self.M):
            q = self.rope(self.q[r], r)
            k = self.rope(self.k[r], r)
            ttnn.experimental.paged_fused_update_cache(kc, k, vc, self.v[r], update_idxs_tensor=self.pos_t[r])
            a = ttnn.transformer.scaled_dot_product_attention_decode(
                q, kc, vc, cur_pos_tensor=self.pos_t[r], program_config=self.spc,
                compute_kernel_config=self.sck, memory_config=ttnn.L1_MEMORY_CONFIG)
            a_list.append(a)
        self.f_o(*self.st["o"][li], *a_list, *self.fd)
        self.norm_all(h0, self.g_post[li], self.fd, h1)
        self.f_gu(*self.st["gu"][li], self.gate, self.up)
        ttnn.mul(self.gate, self.up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=self.act)
        self.f_dn(*self.st["down"][li], self.act, *self.fd)

    def lm_head(self):
        h0, h1 = self.fh
        self.norm_all(h1, self.g_f, self.fd, h0)
        for i, f in enumerate(self.f_head):
            f(*self.head[i], *self.logits_t)

    def full(self):
        for li in range(self.cfg.nl):
            self.layer(li)
        self.lm_head()

    def load_batch(self, toks):
        padded = list(toks) + [toks[-1]] * (self.M - len(toks))
        for r in range(self.M):
            p = min(self.pos + r, self.L - 1)
            self.s_h[r].v.copy_(self.emb[padded[r]])
            self.s_cos[r].v[self.r_idx] = self.cos[p]
            self.s_sin[r].v[self.r_idx] = self.sin[p]
            self.s_h[r].send()
            self.s_cos[r].send()
            self.s_sin[r].send()
            ttnn.copy_host_to_device_tensor(self.pos_h[p], self.pos_t[r])

    def read_row(self, r):
        v = self.s_logits[r].recv().view(self.nc, self.head.n, -1)
        return v.transpose(0, 1).reshape(-1)[:self.cfg.V].float()

    def forward(self, tok, want_logits=True):
        out = self.forward_batch([tok], advance=1, want_logits=want_logits)
        return out[0] if want_logits else None

    def forward_batch(self, toks, advance=None, want_logits=True):
        self.load_batch(toks)
        ttnn.execute_trace(self.dev, self.t_full, cq_id=0, blocking=not want_logits)
        self.pos += (len(toks) if advance is None else advance)
        return [self.read_row(r) for r in range(len(toks))] if want_logits else None

    def prefill(self, ids):
        self.pos = 0
        body = ids[:-1]
        for i in range(0, len(body), self.M):
            chunk = body[i:i + self.M]
            self.forward_batch(chunk, advance=len(chunk), want_logits=False)
        return ids[-1]

    def close(self):
        if self.t_full is not None:
            ttnn.release_trace(self.dev, self.t_full)
            self.t_full = None


def spec_generate(target, draft, prompt_ids, n_tokens):
    cur = target.prefill(prompt_ids)
    draft.pos = 0
    for t in prompt_ids[:-1]:
        draft.forward(t, want_logits=False)

    out_ids = []
    draft_proposed = 0
    draft_accepted = 0
    steps = 0
    t_draft = 0.0
    t_verify = 0.0
    t0 = time.perf_counter()
    while len(out_ids) < n_tokens:
        p = target.pos
        rem = n_tokens - len(out_ids)
        k = min(target.M - 1, rem - 1)
        d_toks = []
        if k > 0:
            td0 = time.perf_counter()
            x = cur
            for _ in range(k):
                dl = draft.forward(x, want_logits=True)
                dn = int(dl.argmax())
                d_toks.append(dn)
                x = dn
            t_draft += time.perf_counter() - td0
        tv0 = time.perf_counter()
        v_logits = target.forward_batch([cur, *d_toks], advance=0, want_logits=True)
        t_verify += time.perf_counter() - tv0
        t_toks = [int(l.argmax()) for l in v_logits]

        acc = 0
        emitted = [t_toks[0]]
        for i in range(k):
            if t_toks[i] == d_toks[i]:
                acc += 1
                emitted.append(t_toks[i + 1])
            else:
                break
        draft_proposed += k
        draft_accepted += acc
        steps += 1

        kept = emitted[:n_tokens - len(out_ids)]
        out_ids.extend(kept)
        if len(out_ids) >= n_tokens:
            break
        n_emit = len(kept)
        target.pos = p + n_emit
        if k > 0 and acc == k:
            td0 = time.perf_counter()
            draft.forward(d_toks[k - 1], want_logits=False)
            t_draft += time.perf_counter() - td0
        else:
            draft.pos = p + n_emit
        cur = kept[-1]
    elapsed = time.perf_counter() - t0
    return dict(
        ids=out_ids,
        n_tokens=len(out_ids),
        elapsed_s=elapsed,
        tok_per_s=len(out_ids) / elapsed if elapsed > 0 else 0.0,
        steps=steps,
        mean_tok_per_step=len(out_ids) / steps if steps else 0.0,
        draft_proposed=draft_proposed,
        draft_accepted=draft_accepted,
        acceptance_rate=(draft_accepted / draft_proposed) if draft_proposed else 0.0,
        draft_ms=t_draft * 1e3,
        verify_ms=t_verify * 1e3,
    )


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-8b", action="store_true", help="Self-test M=4 vs M=1 bit-exactness on 8B r5_cal")
    ap.add_argument("--target-packed", default="weights/llama70b_real")
    ap.add_argument("--draft-weights", default="weights/r5_cal")
    ap.add_argument("--draft-layout", default="weights/layout/r5_cal.npz")
    ap.add_argument("--draft-snap", default=DEFAULT_SNAP)
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--sbk", type=int, default=64)
    ap.add_argument("--kv-bfp8", action="store_true")
    ap.add_argument("--eval-text", default="data/wiki_test.txt")
    ap.add_argument("--wikitext-tokens", type=int, default=64)
    ap.add_argument("--ref-json", default="", help="Optional M=1 reference JSON (e.g. out/r70n.json) to check token identity")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    therm0 = check_thermal()
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
    try:
        if args.verify_8b:
            a8 = argparse.Namespace(
                weights=args.draft_weights, layout=args.draft_layout, snap=args.draft_snap,
                packed="", synthetic=False, uniform="bfp4", head_fmt="bfp8", head_chunk=32768,
                cpb=4, sbk=32, max_len=512, kv_bfp8=True, sdpa_fp32=False, ring=False, chunk=8, no_verify=False,
            )
            cfg8 = Config(os.path.join(args.draft_snap, "config.json"))
            tok = load_tokenizer(args.draft_snap)
            m1 = LlamaDecoder(dev, cfg8, SavedSource(cfg8, a8), a8)
            m4 = MultiRowLlamaDecoder(dev, cfg8, SavedSource(cfg8, a8), a8, M=args.M)
            prompt = chat_ids(tok, SUITE[0][1])
            # M=1 greedy
            m1.pos = 0
            for t in prompt[:-1]:
                m1.forward(t, want_logits=False)
            cur1, ids1, log1 = prompt[-1], [], []
            for _ in range(16):
                l = m1.forward(cur1, want_logits=True)
                log1.append(l)
                cur1 = int(l.argmax())
                ids1.append(cur1)
            # M=4 verifying the exact same tokens in chunks of 4
            cur4 = m4.prefill(prompt)
            ids4, pccs = [], []
            for i in range(0, 16, args.M):
                batch = [cur4] + ids1[i:i + args.M - 1]
                ls = m4.forward_batch(batch, advance=len(batch), want_logits=True)
                for j, l in enumerate(ls):
                    ids4.append(int(l.argmax()))
                    pccs.append(pcc(l, log1[i + j]))
                cur4 = ids1[i + args.M - 1]
            print("8B M=1 ids:", ids1)
            print("8B M=4 ids:", ids4)
            print("EXACT MATCH:", ids1 == ids4, "min logit PCC:", min(pccs))
            print("8B M=1 trace ms:", trace_ms(dev, m1.t_full, 5), "M=4 trace ms:", trace_ms(dev, m4.t_full, 5))
            m1.close(); m4.close()
            check_thermal()
            return

        # Full 70B (M=4) + 8B (M=1) speculative decoding
        tcfg_path = os.path.join(args.target_packed, "config.json")
        cfg70 = Config(tcfg_path)
        a70 = argparse.Namespace(
            packed=args.target_packed, weights="", layout="", snap=args.target_packed,
            synthetic=False, uniform="bfp4", head_fmt="bfp8", head_chunk=32768,
            cpb=4, sbk=args.sbk, max_len=args.max_len, kv_bfp8=args.kv_bfp8, sdpa_fp32=False, ring=False, chunk=4, no_verify=False,
        )
        print("Loading 70B M=4 target...", flush=True)
        target = MultiRowLlamaDecoder(dev, cfg70, PackedSource(cfg70, a70), a70, M=args.M, defer_capture=True)
        print(f"70B loaded: dram={target.dram_bytes / 1024**3:.2f} GiB, total_used={S.dram_used(dev) / 1024**3:.2f} GiB", flush=True)

        a8 = argparse.Namespace(
            weights=args.draft_weights, layout=args.draft_layout, snap=args.draft_snap,
            packed="", synthetic=False, uniform="bfp4", head_fmt="bfp8", head_chunk=32768,
            cpb=4, sbk=args.sbk, max_len=args.max_len, kv_bfp8=args.kv_bfp8, sdpa_fp32=False, ring=False, chunk=8, no_verify=True,
        )
        cfg8 = Config(os.path.join(args.draft_snap, "config.json"))
        print("Loading 8B M=1 draft (sharing cb1)...", flush=True)
        draft = MultiRowLlamaDecoder(dev, cfg8, SavedSource(cfg8, a8), a8, M=1, share_cb1=target.geo["qkv"], hc=(0, 0), vc=(1, 0), defer_capture=True)
        print("Warming up & capturing 70B M=4 and 8B M=1 traces...", flush=True)
        target.full(); draft.full(); ttnn.synchronize_device(dev)
        target.t_full = capture(dev, target.full)
        draft.t_full = capture(dev, draft.full)
        total_dram = S.dram_used(dev)
        print(f"8B loaded: total_dram={total_dram / 1024**3:.2f} / {S.dram_total(dev) / 1024**3:.2f} GiB", flush=True)

        t70_ms = trace_ms(dev, target.t_full, 5)
        t8_ms = trace_ms(dev, draft.t_full, 10)
        print(f"Trace times: 70B M={args.M} = {t70_ms:.2f} ms, 8B M=1 = {t8_ms:.2f} ms", flush=True)

        tok = load_tokenizer(args.target_packed)
        ref_samples = {}
        if args.ref_json and os.path.exists(args.ref_json):
            ref_samples = json.load(open(args.ref_json)).get("samples", {})

        results = {}
        tot_tok, tot_s, tot_prop, tot_acc, tot_steps = 0, 0.0, 0, 0, 0
        for name, prompt_txt, _ in SUITE[:4]:
            pids = chat_ids(tok, prompt_txt)
            r = spec_generate(target, draft, pids, args.tokens)
            r["text"] = tok.decode(r["ids"])
            if name in ref_samples:
                r["exact_match_m1"] = (r["ids"] == ref_samples[name]["ids"][:len(r["ids"])])
            results[name] = r
            tot_tok += r["n_tokens"]
            tot_s += r["elapsed_s"]
            tot_prop += r["draft_proposed"]
            tot_acc += r["draft_accepted"]
            tot_steps += r["steps"]
            print(f"[{name}] {r['tok_per_s']:.2f} tok/s ({r['n_tokens']} tok in {r['elapsed_s']:.2f}s), "
                  f"acc={r['acceptance_rate']*100:.1f}% ({r['draft_accepted']}/{r['draft_proposed']}), "
                  f"tok/step={r['mean_tok_per_step']:.2f}, match_m1={r.get('exact_match_m1')}", flush=True)
            check_thermal()

        # Also test WikiText continuation
        if args.wikitext_tokens > 0:
            eval_batch, _ = build_eval(tok, open(args.eval_text).read())
            wt_ids = [int(x) for x in eval_batch[0][:64]]
            rw = spec_generate(target, draft, wt_ids, args.wikitext_tokens)
            rw["text"] = tok.decode(rw["ids"])
            results["wikitext"] = rw
            print(f"[wikitext] {rw['tok_per_s']:.2f} tok/s, acc={rw['acceptance_rate']*100:.1f}% "
                  f"({rw['draft_accepted']}/{rw['draft_proposed']}), tok/step={rw['mean_tok_per_step']:.2f}", flush=True)
            check_thermal()

        summary = dict(
            M=args.M,
            k_draft=args.M - 1,
            target_packed=args.target_packed,
            draft_weights=args.draft_weights,
            max_len=args.max_len,
            total_dram_bytes=total_dram,
            dram_total_bytes=S.dram_total(dev),
            target_trace_ms=t70_ms,
            draft_trace_ms=t8_ms,
            suite_tokens=tot_tok,
            suite_elapsed_s=tot_s,
            suite_tok_per_s=tot_tok / tot_s if tot_s > 0 else 0.0,
            suite_acceptance_rate=tot_acc / tot_prop if tot_prop else 0.0,
            suite_mean_tok_per_step=tot_tok / tot_steps if tot_steps else 0.0,
            thermal_before=therm0,
            thermal_after=thermal(),
            samples=results,        )
        print(f"=== SUITE SUMMARY: {summary['suite_tok_per_s']:.2f} tok/s, "
              f"acc={summary['suite_acceptance_rate']*100:.1f}%, "
              f"tok/step={summary['suite_mean_tok_per_step']:.2f} ===", flush=True)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            json.dump(summary, open(args.out, "w"), indent=1)
        target.close(); draft.close()
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
