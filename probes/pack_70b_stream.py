"""Stream a Llama-family checkpoint from Hugging Face and pack it layer by layer.

Only the safetensors shards that hold the current layer are kept on disk. Each
finished layer is written as fused, bank-ordered compressed bytes that
decode_llama_card.py --packed loads directly, and shards are deleted as soon as
no remaining layer needs them.

Calibration activations are carried forward through the original BF16 layers,
or through the compressed layers for a sequential recipe (r5_seq). The next
shard is downloaded while the current layer is packed. The run can be resumed:
finished layers are skipped.

r6_70b keeps the r5_cal quantizer and reshapes the layer budget from the
per-layer error of an earlier pack (--err-from), boosting the high-error band
(--boost-layers). With --eval-text the same pass also carries the evaluation
sets through the original BF16 layers, the newly packed layers and any earlier
pack named by --compare, and writes BF16 perplexity and KL to eval.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_matmul as S  # noqa: E402
from bakeoff_8b import ATTN, MLP, hf, kn  # noqa: E402
from bfp import FMT_INDEX, PROJS, bfp_row, proj_name, qdq_bfp2_mse  # noqa: E402
from decode_8b_card import GROUPS, fuse, head_table  # noqa: E402
from decode_llama_card import Config, load_tokenizer  # noqa: E402
from llama_stream import Llama  # noqa: E402
from round3_8b import balance_mlp_layout, bank_bytes  # noqa: E402
from round4_8b import awq_scale, bfp4_mse, bfp8_table, select_tiles, tile_scores  # noqa: E402
from round5_8b import BIAS, DAMP, RECIPES, advance, gptq_inv, inverse_h, layer_weights  # noqa: E402

HF = "https://huggingface.co"
RECIPES = dict(RECIPES, r6_70b=dict(RECIPES["r5_cal"], kl=True, err=True), r5_cal_hi=dict(RECIPES["r5_cal"], hi=True))


def disk_pct(path, extra=0):
    u = shutil.disk_usage(path)
    used = u.used + extra
    return 100.0 * used / (used + max(0, u.free - extra))


def remote_size(url):
    r = subprocess.run(["curl", "-fsSLI", "--connect-timeout", "20", url], capture_output=True, text=True)
    sizes = [int(l.split(":")[1]) for l in r.stdout.splitlines() if l.lower().startswith("content-length:")]
    return sizes[-1] if sizes else 0


def fetch(url, dst):
    tmp = dst + ".part"
    for attempt in range(8):
        r = subprocess.run(["curl", "-fsSL", "--connect-timeout", "20", "--speed-limit", "100000", "--speed-time", "30",
                            "-C", "-", "-o", tmp, url])
        if r.returncode == 0:
            os.replace(tmp, dst)
            return
        if r.returncode == 33 and os.path.exists(tmp):
            os.remove(tmp)
        time.sleep(3)
    raise SystemExit(f"download failed: {url}")


class Shards:
    def __init__(self, repo, rev, root):
        self.base = f"{HF}/{repo}/resolve/{rev}"
        self.root = root
        os.makedirs(root, exist_ok=True)
        for f in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
            p = os.path.join(root, f)
            if not os.path.exists(p):
                fetch(f"{self.base}/{f}", p)
        self.index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.downloaded = 0
        self.peak = 0
        self.bg = None
        self.max_disk = 95.0
        self.no_prefetch = False

    def fits(self, s):
        p = os.path.join(self.root, s)
        have = os.path.getsize(p + ".part") if os.path.exists(p + ".part") else 0
        return disk_pct(self.root, max(0, remote_size(f"{self.base}/{s}") - have)) <= self.max_disk

    def _fetch(self, s):
        p = os.path.join(self.root, s)
        if not os.path.exists(p):
            if not self.fits(s):
                raise SystemExit(f"downloading {s} would exceed {self.max_disk}% disk use")
            t0 = time.time()
            fetch(f"{self.base}/{s}", p)
            sz = os.path.getsize(p)
            self.downloaded += sz
            print(f"fetched {s} {sz / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)

    def prefetch(self, names):
        """Start downloading the first missing shard among names in the background."""
        if self.bg is not None or self.no_prefetch:
            return
        for n in names:
            s = self.index[n]
            if not os.path.exists(os.path.join(self.root, s)):
                if not self.fits(s):
                    return
                err = []

                def run():
                    try:
                        self._fetch(s)
                    except BaseException as e:  # retried in the foreground by need()
                        err.append(e)
                t = threading.Thread(target=run, daemon=True)
                t.start()
                self.bg = (s, t)
                return

    def wait(self):
        if self.bg is not None:
            self.bg[1].join()
            self.bg = None

    def need(self, names):
        for s in sorted({self.index[n] for n in names}):
            if self.bg is not None and self.bg[0] == s:
                self.wait()
            self._fetch(s)
        self.peak = max(self.peak, sum(os.path.getsize(os.path.join(self.root, f)) for f in os.listdir(self.root) if f.endswith(".safetensors")))

    def get(self, name):
        self.need([name])
        with safe_open(os.path.join(self.root, self.index[name]), framework="pt") as f:
            return f.get_tensor(name)

    def release(self, keep):
        live = {self.index[n] for n in keep}
        for f in os.listdir(self.root):
            if f.endswith(".safetensors") and f not in live:
                os.remove(os.path.join(self.root, f))


class StreamLlama(Llama):
    def __init__(self, shards):
        c = Config(os.path.join(shards.root, "config.json"))
        self.cfg, self.W, self.dtype = c.cfg, shards, torch.bfloat16
        self.nh, self.nkv, self.hd, self.eps, self.nl = c.nh, c.nkv, c.hd, c.eps, c.nl
        self.inv_freq = c.inv_freq
        self.conf = c


def layer_names(li):
    return [proj_name(li, p) for p, _ in PROJS] + [f"model.layers.{li}.input_layernorm.weight",
                                                    f"model.layers.{li}.post_attention_layernorm.weight"]


def plan_for(cfg, conf, target, lw):
    dims = conf.dims
    attn = sum(dims[p][0] * dims[p][1] for p in ATTN)
    body = sum(k * n for k, n in dims.values())

    def build(sc):
        out = {}
        for li in range(conf.nl):
            depth = lw[li] if cfg["kl"] else 1.15 - 0.3 * li / (conf.nl - 1)
            for p in MLP:
                k, n = dims[p]
                tot = (k // 32) * (n // 32)
                out[(li, p)] = min(tot, int(math.floor(min(1.0, sc * BIAS[p] * depth) * tot + 1e-9)))
        return out

    hi_mode = bool(cfg.get("hi"))
    attn_b, base_b, step_b = (8.5, 4.5, 4.0) if hi_mode else (4.5, 2.5, 2.0)

    def bpw(pl):
        bits = attn * attn_b * conf.nl
        for (li, p), keep in pl.items():
            k, n = dims[p]
            bits += k * n * base_b + keep * 1024 * step_b
        return bits / (body * conf.nl)
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if bpw(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    return build(lo)


def err_weights(stats, nl, boost=(50, 70), gain=1.5, power=0.5):
    """Layer budget from smoothed per-layer error, with an extra boost on one band."""
    e = np.array([s["rel_err"] for s in stats], dtype=np.float64)
    e = np.interp(np.linspace(0, len(e) - 1, nl), np.arange(len(e)), e)
    sm = np.convolve(np.pad(e, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    w = np.clip((sm / sm.mean()) ** power, 0.5, 1.8)
    w[boost[0]:boost[1] + 1] *= gain
    return w


def plan_boosted(conf, base_bpw, target, lw):
    """Keep every layer's base allocation and hand out the extra BFP4 tiles by lw."""
    base = plan_for(dict(kl=False), conf, base_bpw, lw)
    attn = sum(conf.dims[p][0] * conf.dims[p][1] for p in ATTN)
    body = sum(k * n for k, n in conf.dims.values())

    def build(sc):
        out = {}
        for (li, p), keep in base.items():
            k, n = conf.dims[p]
            tot = (k // 32) * (n // 32)
            out[(li, p)] = min(tot, keep + int(math.floor(sc * BIAS[p] * lw[li] * tot + 1e-9)))
        return out

    def bpw(pl):
        bits = attn * 4.5 * conf.nl
        for (li, p), keep in pl.items():
            k, n = conf.dims[p]
            bits += k * n * 2.5 + keep * 1024 * 2.0
        return bits / (body * conf.nl)
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bpw(build(mid)) <= target else (lo, mid)
    return build(lo)


def plan_layout(plan, conf, hi=False):
    """A bank-balanced tile layout with the plan's exact upgraded tile counts, for fit checks."""
    rng = np.random.default_rng(0)
    afmt = FMT_INDEX["bfp8"] if hi else FMT_INDEX["bfp4"]
    up_fmt = FMT_INDEX["bfp8"] if hi else FMT_INDEX["bfp4"]
    lo_fmt = FMT_INDEX["bfp4"] if hi else FMT_INDEX["bfp2"]
    out = {}
    for li in range(conf.nl):
        for p in ATTN:
            k, n = conf.dims[p]
            out[f"{li}.{p}.a"] = np.full((k // 32, n // 32), afmt, np.int8)
        for p in MLP:
            k, n = conf.dims[p]
            t_up = select_tiles(torch.from_numpy(rng.random((k // 32, n // 32))), plan[(li, p)], 8)
            out[f"{li}.{p}.a"] = np.where(t_up.numpy(), up_fmt, lo_fmt).astype(np.int8)
    return out


def plan_bytes(plan, conf, hi=False):
    attn = sum(conf.dims[p][0] * conf.dims[p][1] for p in ATTN)
    attn_b, base_b, step_b = (8.5, 4.5, 4.0) if hi else (4.5, 2.5, 2.0)
    per = []
    for li in range(conf.nl):
        bits = attn * attn_b
        for p in MLP:
            k, n = conf.dims[p]
            bits += k * n * base_b + plan[(li, p)] * 1024 * step_b
        per.append(bits / 8)
    return per


def first_order(model, h, cs):
    """Residual order from layer 0, fixed before any layer is packed."""
    L = model.layer(0)
    h1 = model.attn_half(h, L, cs)
    x = model.norm(h1, L["post_norm"])[:, 1:].float()
    w2 = torch.zeros(x.shape[-1])
    for p in ("gate_proj", "up_proj"):
        for r in range(0, L[p].shape[0], 1024):
            w2 += (L[p][r:r + 1024].float() ** 2).sum(0)
    s = (x ** 2).mean((0, 1)) * w2
    t = torch.argsort(s, descending=True).view(-1, 32)
    perm = torch.arange(t.shape[0]).view(-1, 8).T.reshape(-1)
    return t[perm].reshape(-1)


def chunked(fn, w, rows=256):
    out = torch.empty_like(w)
    for r in range(0, w.shape[0], rows):
        out[r:r + rows] = fn(w[r:r + rows])
    return out


def scores(w, dh):
    return torch.cat([tile_scores(w[r:r + 256], dh[r:r + 256]) for r in range(0, w.shape[0], 256)])


def awq(ws, x, fmt="bfp2", cols=0):
    """awq_scale, optionally searched on an even subsample of output columns."""
    if cols:
        ws = [w if w.shape[1] <= cols else w[:, (torch.linspace(0, w.shape[1] // 32 - 1, cols // 32).long()[:, None] * 32 + torch.arange(32)).reshape(-1)] for w in ws]
    return awq_scale(ws, x, fmt)[0]


def perm_cov(h, s, order):
    inv = 1.0 / s
    out = torch.empty_like(h)
    c = inv[order]
    for r in range(0, h.shape[0], 1024):
        idx = order[r:r + 1024]
        out[r:r + 1024] = h[idx][:, order] * inv[idx][:, None] * c[None]
    return out


def inv_h(h, damp):
    """inverse_h that raises the damping until the Hessian factorizes."""
    for _ in range(6):
        try:
            return inverse_h(h, damp)
        except torch.linalg.LinAlgError:
            damp *= 2
            print(f"raising GPTQ damping to {damp}", flush=True)
    return inverse_h(h, damp)


def bfp8_mat(x):
    return bfp_row(x.reshape(-1), 7).reshape(x.shape)


def gptq_inv_hi(w, Hi, t8, block=128):
    """gptq_inv with BFP4 base tiles and BFP8 upgraded tiles."""
    k, n = w.shape
    W = w.clone()
    Hinv = torch.linalg.cholesky(Hi, upper=True)
    Q = torch.empty_like(W)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        Wb = W[i1:i2].clone()
        E = torch.empty_like(Wb)
        Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            r = i1 + i
            if r % 32 == 0:
                cols = t8[r // 32].nonzero()[:, 0]
                ci = (cols[:, None] * 32 + torch.arange(32)).reshape(-1)
                full = cols.numel() == n // 32
            row = Wb[i]
            if full:
                q = bfp_row(row, 7)
            else:
                q = bfp4_mse(row)
                if ci.numel():
                    q[ci] = bfp_row(row[ci], 7)
            Q[r] = q
            err = (row - q) / Hb[i, i]
            if i + 1 < i2 - i1:
                Wb[i + 1:].addr_(Hb[i, i + 1:], err, alpha=-1)
            E[i] = err
        if i2 < k:
            W[i2:].addmm_(Hinv[i1:i2, i2:].T, E, alpha=-1)
    return Q


def balance_mlp_layout_hi(lay, li, banks=8):
    """Bank-balance a BFP4/BFP8 MLP layer by upgraded BFP8 tile count."""
    g, u, d = (f"{li}.{p}" for p in MLP)
    if f"{g}.n" not in lay:
        return
    ag, au, ad = lay[g + ".a"], lay[u + ".a"], lay[d + ".a"]
    T = ag.shape[1]
    per = T // banks
    cg = (ag == FMT_INDEX["bfp8"]).sum(0).astype(np.float64)
    cu = (au == FMT_INDEX["bfp8"]).sum(0).astype(np.float64)
    load = np.zeros((banks, 2))
    slots = [[] for _ in range(banks)]
    for t in np.argsort(-(cg + cu), kind="stable"):
        best, cost = -1, np.inf
        for b in range(banks):
            if len(slots[b]) == per:
                continue
            c = ((load[b, 0] + cg[t]) / (cg.mean() * per + 1e-9)) ** 2 + ((load[b, 1] + cu[t]) / (cu.mean() * per + 1e-9)) ** 2
            if c < cost:
                best, cost = b, c
        slots[best].append(int(t))
        load[best] += (cg[t], cu[t])
    for metric in (cg, cu, cg, cu):
        for _ in range(T):
            tot = np.array([metric[s].sum() for s in slots])
            hi_b, lo_b = int(tot.argmax()), int(tot.argmin())
            if tot[hi_b] - tot[lo_b] <= 1:
                break
            a_i = max(range(per), key=lambda i: metric[slots[hi_b][i]])
            b_i = min(range(per), key=lambda i: metric[slots[lo_b][i]])
            if metric[slots[hi_b][a_i]] <= metric[slots[lo_b][b_i]]:
                break
            slots[hi_b][a_i], slots[lo_b][b_i] = slots[lo_b][b_i], slots[hi_b][a_i]
    order = np.array([t for s in slots for t in s], dtype=np.int64)
    elem = (order[:, None] * 32 + np.arange(32)).reshape(-1)
    lay[g + ".a"] = ag[:, order]
    lay[u + ".a"] = au[:, order]
    lay[d + ".a"] = ad[order]
    lay[g + ".n"] = lay[g + ".n"][elem]
    lay[u + ".n"] = lay[u + ".n"][elem]
    lay[d + ".k"] = lay[d + ".k"][elem]


def gptq_lean(w, h, keep, damp, obs=False, banks=0, tile_order=True, inv=None, block=0, hi=False):
    """tiled5 with chunked tile scoring and an optional block-diagonal Hessian."""
    k, n = w.shape
    kt = k // 32
    dh = torch.diag(h).clone() if isinstance(h, torch.Tensor) else torch.cat([torch.diag(b) for b in h])
    tot = kt * (n // 32)
    run_inv = gptq_inv_hi if hi else gptq_inv
    up_fmt = FMT_INDEX["bfp8"] if hi else FMT_INDEX["bfp4"]
    lo_fmt = FMT_INDEX["bfp4"] if hi else FMT_INDEX["bfp2"]
    if block and k > block:
        blocks = h if isinstance(h, list) else [h[i:i + block, i:i + block].clone() for i in range(0, k, block)]
        invs = [inv_h(b, damp) for b in blocks]
        del blocks
        di = torch.cat([torch.diag(Hi) for Hi, _ in invs])
        t_up = torch.ones(kt, n // 32, dtype=torch.bool) if keep >= tot else select_tiles(scores(w, 1.0 / di if obs else dh), keep, banks)
        q = torch.empty_like(w)
        for j, (Hi, dead) in enumerate(invs):
            r0 = j * block
            wb = w[r0:r0 + block].clone()
            wb[dead] = 0
            q[r0:r0 + block] = run_inv(wb, Hi, t_up[r0 // 32:(r0 + wb.shape[0]) // 32])
            invs[j] = None
        return q, np.where(t_up.numpy(), up_fmt, lo_fmt).astype(np.int8)
    Hi, dead = inv if inv is not None else inv_h(h, damp)
    t_up = torch.ones(kt, n // 32, dtype=torch.bool) if keep >= tot else select_tiles(scores(w, 1.0 / torch.diag(Hi) if obs else dh), keep, banks)
    imp = dh * sum_sq(w)
    inner = torch.argsort(imp.view(kt, 32), dim=1, descending=True)
    rows = torch.argsort(imp.view(kt, 32).sum(1), descending=True) if tile_order else torch.arange(kt)
    order = (inner[rows] + rows[:, None] * 32).reshape(-1)
    ww = w[order]
    ww[dead[order]] = 0
    Hp = perm_rows(Hi, order)
    if inv is None:
        del Hi
    qs = run_inv(ww, Hp, t_up[rows])
    del Hp, ww
    q = torch.empty_like(w)
    q[order] = qs
    return q, np.where(t_up.numpy(), up_fmt, lo_fmt).astype(np.int8)


def perm_rows(h, order):
    out = torch.empty_like(h)
    for r in range(0, h.shape[0], 1024):
        out[r:r + 1024] = h[order[r:r + 1024]][:, order]
    return out


def sum_sq(w):
    return torch.cat([(w[r:r + 1024] ** 2).sum(1) for r in range(0, w.shape[0], 1024)])


def collect_lean(model, h, L, cs, block=0):
    """round5_8b.collect; with block set, the down_proj Hessian is kept block-diagonal."""
    H, X, outs = {}, {}, []
    total = h.shape[0] * (h.shape[1] - 1)
    stride = max(1, total // 512)

    def tap(name, x):
        xx = x[:, 1:].reshape(-1, x.shape[-1])
        X.setdefault(name, []).append(xx[::stride].float().clone())
        for j in range(0, xx.shape[0], 512):
            c = xx[j:j + 512]
            if name == "d" and block:
                acc = H.setdefault("d", torch.zeros(c.shape[1]))
                acc += (c.float() ** 2).sum(0)
                H.setdefault("dx", []).append(c.clone())
                continue
            cf = c.float()
            g = cf.T @ cf
            H[name] = g if name not in H else H[name].add_(g)
    for i in range(0, h.shape[0], 4):
        outs.append(model.mlp_half(model.attn_half(h[i:i + 4], L, cs, tap), L, tap))
    for n in list(H):
        if n != "dx":
            H[n] /= total
    return torch.cat(outs), H, {n: torch.cat(v)[:512] for n, v in X.items()}


def quantize_layer(L0, H, X, ro, li, cfg, plan, cols=0, block=0):
    L, lay = dict(L0), {}

    def put(p, q, a, k=None, n=None):
        L[p] = hf(q)
        lay[f"{li}.{p}.a"] = a
        if k is not None:
            lay[f"{li}.{p}.k"] = k.numpy().astype(np.int32)
        if n is not None:
            lay[f"{li}.{p}.n"] = n.numpy().astype(np.int32)

    s_qkv = awq([kn(L0[p]) for p in ("q_proj", "k_proj", "v_proj")], X["qkv"], "bfp4", cols)
    L["in_norm"] = (L0["in_norm"].float() / s_qkv).to(torch.bfloat16)
    Hq = perm_cov(H.pop("qkv"), s_qkv, ro)
    iq = inv_h(Hq, DAMP["attn"]) if cfg["attn"] == "gptq" else None
    for p in ATTN:
        Kp = kn(L0[p])
        k, n = Kp.shape
        w, hp = (Kp[:, ro], H["o"]) if p == "o_proj" else ((Kp * s_qkv[:, None])[ro], Hq)
        del Kp
        hi_mode = bool(cfg.get("hi"))
        if cfg["attn"] == "gptq":
            q, _ = gptq_lean(w, hp, (k // 32) * (n // 32), DAMP["attn"], inv=None if p == "o_proj" else iq, hi=hi_mode)
        else:
            q = chunked(bfp8_mat if hi_mode else bfp4_mse, w)
        del w
        o = torch.empty_like(q)
        a = np.full((k // 32, n // 32), FMT_INDEX["bfp8"] if hi_mode else FMT_INDEX["bfp4"], np.int8)
        if p == "o_proj":
            o[:, ro] = q
            put(p, o, a, n=ro)
        else:
            o[ro] = q
            put(p, o, a, k=ro)
        del q, o
    del Hq, iq
    H.pop("o")
    gc.collect()

    hi_mode = bool(cfg.get("hi"))
    mlp_awq_fmt = "bfp4" if hi_mode else "bfp2"
    s_gu = awq([kn(L0["gate_proj"]), kn(L0["up_proj"])], X["gu"], fmt=mlp_awq_fmt, cols=cols)
    s_d = awq([kn(L0["down_proj"])], X["d"], fmt=mlp_awq_fmt, cols=cols)
    Hd = H.pop("d")
    dd = (Hd if block else torch.diag(Hd)) / s_d ** 2
    Dw = L0["down_proj"]
    dsq = torch.zeros(Dw.shape[1])
    for r in range(0, Dw.shape[0], 1024):
        dsq += (Dw[r:r + 1024].float() ** 2).sum(0)
    dorder = torch.argsort(dd * dsq * s_d ** 2, descending=True)
    blocks = dorder.view(-1, 128)
    gm = torch.cat([L0["gate_proj"][r:r + 1024].float().abs().mean(1) for r in range(0, L0["gate_proj"].shape[0], 1024)])
    dorder = blocks.gather(1, torch.argsort(gm[blocks], dim=1)).reshape(-1)
    if block:
        dx = H.pop("dx")
        tot = sum(c.shape[0] for c in dx)
        sc = 1.0 / s_d[dorder]
        Hdp = []
        for i in range(0, len(dorder), block):
            idx = dorder[i:i + block]
            b = torch.zeros(len(idx), len(idx))
            for c in dx:
                cc = c[:, idx].float()
                b.addmm_(cc.T, cc)
            b /= tot
            s_ = sc[i:i + block]
            Hdp.append(b * s_[:, None] * s_[None])
        del dx
    else:
        Hdp = perm_cov(Hd, s_d, dorder)
    del Hd
    gc.collect()
    Gp = kn(L0["gate_proj"][dorder][:, ro]) * s_gu[ro][:, None]
    Up = kn(L0["up_proj"][dorder][:, ro]) * s_gu[ro][:, None] / s_d[dorder][None]
    Hg = perm_cov(H.pop("gu"), s_gu, ro)
    gain = 1.0
    if cfg["gain"] and not hi_mode:
        xs = (X["gu"] / s_gu)[:, ro]
        y = xs @ Gp
        yq = torch.cat([xs @ qdq_bfp2_mse(Gp[:, c:c + 4096]) for c in range(0, Gp.shape[1], 4096)], 1)
        gain = min(1.12, max(1.0, 1.0 + 0.5 * (float((yq * y).sum() / (yq * yq).sum()) - 1.0)))
        Up = Up / gain
    L["post_norm"] = (L0["post_norm"].float() / s_gu * gain).to(torch.bfloat16)
    ig = inv_h(Hg, DAMP["gate_proj"])
    for p in ("gate_proj", "up_proj"):
        W = Gp if p == "gate_proj" else Up
        q, a = gptq_lean(W, Hg, plan[(li, p)], DAMP[p], cfg["obs"], inv=ig, hi=hi_mode)
        o = torch.empty_like(q)
        o[ro[:, None], dorder[None]] = q
        put(p, o, a, k=ro, n=dorder)
        del q, o, W
        if p == "gate_proj":
            Gp = None
        else:
            Up = None
        gc.collect()
    del ig, Hg
    gc.collect()
    Dp = kn(L0["down_proj"][ro][:, dorder]) * s_d[dorder][:, None]
    q, a = gptq_lean(Dp, Hdp, plan[(li, "down_proj")], DAMP["down_proj"], cfg["obs"], banks=8, tile_order=False, block=block, hi=hi_mode)
    del Dp, Hdp
    o = torch.empty_like(q)
    o[dorder[:, None], ro[None]] = q
    put("down_proj", o, a, k=dorder, n=ro)
    (balance_mlp_layout_hi if hi_mode else balance_mlp_layout)(lay, li)
    return L, lay


def pack_fused(parts, asg, nc):
    """Pack fuse(parts) one DRAM bank at a time to bound host memory."""
    out, per = [], nc // 8
    for bank in range(8):
        cs = range(bank * per, (bank + 1) * per)
        w = torch.cat([p[:, c * (p.shape[1] // nc):(c + 1) * (p.shape[1] // nc)] for c in cs for p in parts], 1)
        a = np.concatenate([x[:, c * (x.shape[1] // nc):(c + 1) * (x.shape[1] // nc)] for c in cs for x in asg], 1)
        out.append(S.pack_matrix(w, a, banks=1)[0])
    return out


def check_input(K):
    g = torch.Generator().manual_seed(K)
    return torch.randn(K, generator=g).to(torch.bfloat16)


def pack_layer(L, lay, li, nc, ref=None):
    out = {}
    for name, projs in GROUPS.items():
        mats, asg = [], []
        for p in projs:
            enc = L[p].T
            k, n = lay.get(f"{li}.{p}.k"), lay.get(f"{li}.{p}.n")
            if k is not None:
                enc = enc[torch.from_numpy(k.astype(np.int64))]
            if n is not None:
                enc = enc[:, torch.from_numpy(n.astype(np.int64))]
            mats.append(enc)
            asg.append(lay[f"{li}.{p}.a"])
        if ref is not None:
            x = check_input(mats[0].shape[0]).float()
            ys = [torch.cat([x @ m[:, c:c + 4096].float() for c in range(0, m.shape[1], 4096)]) for m in mats]
            ref[name] = fuse([y[None] for y in ys], nc)[0].contiguous()
        parts = pack_fused(mats, asg, nc)
        out[name] = [torch.from_numpy(b) for b in parts]
        del mats
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="unsloth/Llama-3.3-70B-Instruct")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--recipe", default="r5_obs", choices=sorted(RECIPES))
    ap.add_argument("--work", required=True, help="scratch directory for raw shards")
    ap.add_argument("--out", required=True, help="directory for packed layers")
    ap.add_argument("--calib-text", required=True)
    ap.add_argument("--calib-windows", type=int, default=32)
    ap.add_argument("--target-bpw", type=float, default=3.30)
    ap.add_argument("--ablation", default="out/abl5.json")
    ap.add_argument("--err-from", default="", help="packed.json whose per-layer error shapes the r6_70b budget")
    ap.add_argument("--boost-layers", default="50-70", help="inclusive layer band that gets extra budget in r6_70b")
    ap.add_argument("--boost-gain", type=float, default=1.5)
    ap.add_argument("--plan-out", default="", help="only write the planned tile layout here for a DRAM fit check")
    ap.add_argument("--eval-text", default="", help="also stream the evaluation set through the BF16 and packed layers")
    ap.add_argument("--held-text", default="")
    ap.add_argument("--held-windows", type=int, default=8)
    ap.add_argument("--compare", default="", help="comma-separated earlier packed models to score against BF16")
    ap.add_argument("--eval-only", action="store_true", help="stream the evaluation sets without packing any layer")
    ap.add_argument("--save-ref-logprobs", action="store_true", help="keep the BF16 reference log-probabilities")
    ap.add_argument("--max-ram-gib", type=float, default=16.0)
    ap.add_argument("--max-disk-pct", type=float, default=95.0)
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--check-ref", action="store_true", help="save compact CPU matmul outputs of every layer for check_packed.py")
    ap.add_argument("--layers", type=int, default=0, help="stop after this many layers (0 = all)")
    ap.add_argument("--cpb", type=int, default=4)
    ap.add_argument("--head-fmt", default="bfp8", choices=["bfp8", "bfp4"])
    ap.add_argument("--keep-ref", type=int, default=0, help="also save dequantized weights of the first N layers for checks")
    ap.add_argument("--save-ref", action="store_true", help="save dequantized weights of every packed layer for checks")
    ap.add_argument("--awq-cols", type=int, default=0, help="search AWQ scales on this many output columns (0 = all)")
    ap.add_argument("--down-block", type=int, default=0, help="use a block-diagonal down_proj Hessian of this size (0 = full)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    sh = Shards(args.repo, args.rev, args.work)
    sh.max_disk, sh.no_prefetch = args.max_disk_pct, args.no_prefetch
    model = StreamLlama(sh)
    conf = model.conf
    cfg = RECIPES[args.recipe]
    if cfg.get("err"):
        if not args.err_from:
            raise SystemExit(f"{args.recipe} needs --err-from")
        lo, hi = map(int, args.boost_layers.split("-"))
        prev = json.load(open(args.err_from))
        lw = err_weights(prev["stats"], conf.nl, (lo, hi), args.boost_gain)
        plan = plan_boosted(conf, prev["target_bpw"], args.target_bpw, lw)
    else:
        abl = json.load(open(args.ablation))
        src_n = len(abl["local"])
        lw0 = layer_weights(abl, src_n)
        lw = np.interp(np.linspace(0, src_n - 1, conf.nl), np.arange(src_n), lw0)
        plan = plan_for(cfg, conf, args.target_bpw, lw)
    if args.plan_out:
        hi_mode = bool(cfg.get("hi"))
        np.savez_compressed(args.plan_out, **plan_layout(plan, conf, hi=hi_mode))
        per = plan_bytes(plan, conf, hi=hi_mode)
        elems = sum(k * n for k, n in conf.dims.values())
        print(json.dumps({"body_bytes": sum(per), "bpw": sum(per) * 8 / (elems * conf.nl),
                          "layer_bpw": [round(b * 8 / elems, 4) for b in per]}))
        return
    os.makedirs(args.out, exist_ok=True)
    nc = 8 * args.cpb
    tok = load_tokenizer(args.work)
    ev = None
    if args.eval_text:
        import eval_70b_stream as E
        batch, emeta = E.eval_batch(tok, args.eval_text, args.held_text, args.held_windows)
        comps = {os.path.basename(c.rstrip("/")): E.PackedStream(c, conf) for c in args.compare.split(",") if c}
        ecs = model.rope(batch.shape[1])
    elif args.eval_only:
        raise SystemExit("--eval-only needs --eval-text")
    state_p = os.path.join(args.out, "state.pt")
    if os.path.exists(state_p):
        st = torch.load(state_p, weights_only=False)
        start, h, ro, layout = st["next"], st["h"], st["ro"], st["layout"]
        stats = st["stats"]
        ev = st.get("ev")
        if args.eval_text and ev is None:
            raise SystemExit("this run was started without --eval-text")
    else:
        raw = sh.get("model.embed_tokens.weight")
        if args.eval_text:
            ev = {"bf16": raw[batch].clone()}
            for n, c in comps.items():
                ev[n] = c.embed(batch)
        if args.eval_only:
            del raw
            h, ro, start, layout, stats = None, None, 0, {}, []
        else:
            cw = 256
            ids = tok(open(args.calib_text).read()[: args.calib_windows * cw * 8], add_special_tokens=False)["input_ids"]
            cb = torch.tensor([[tok.bos_token_id] + ids[i * cw:(i + 1) * cw] for i in range(args.calib_windows)])
            emb = bfp8_table(raw, "rows")
            h = (emb if cfg["seq"] else raw)[cb].clone()
            if ev is not None:
                ev[args.recipe] = emb[batch].clone()
            del raw
            sh.need(layer_names(0))
            ro = first_order(model, h[:4], model.rope(h.shape[1]))
            torch.save(emb[:, ro].contiguous(), os.path.join(args.out, "emb.pt"))
            del emb
            start, layout, stats = 0, {"residual_order": ro.numpy().astype(np.int32)}, []
    cs = model.rope(h.shape[1]) if h is not None else None
    stop = min(conf.nl, args.layers) if args.layers else conf.nl
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(args.work, f), os.path.join(args.out, f))
    tail = ["model.norm.weight", "lm_head.weight"] if stop == conf.nl else []

    def save_state(li):
        torch.save({"next": li + 1, "h": h, "ro": ro, "layout": layout, "stats": stats, "ev": ev}, state_p + ".tmp")
        os.replace(state_p + ".tmp", state_p)

    for li in range(start, stop):
        t0 = time.time()
        sh.need(layer_names(li))
        rest = [n for j in range(li + 1, stop) for n in layer_names(j)] + tail
        sh.prefetch(rest)
        L0 = model.layer(li)
        if ev is not None:
            ev["bf16"] = E.step(model, ev["bf16"], L0, ecs)
        if args.eval_only:
            del L0
            gc.collect()
            for n, c in comps.items():
                ev[n] = c.advance(model, ev[n], li, ecs)
            sh.release(rest)
            save_state(li)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            print(json.dumps({"layer": li, "seconds": time.time() - t0}), f"peak_rss={rss:.1f}GiB", flush=True)
            if rss > args.max_ram_gib:
                raise SystemExit(f"host RAM above {args.max_ram_gib} GiB; stopping")
            continue
        nxt, H, X = collect_lean(model, h, L0, cs, args.down_block)
        L, lay = quantize_layer(L0, H, X, ro, li, cfg, plan, args.awq_cols, args.down_block)
        del H, X
        ref = advance(model, h[:2], L0, cs)
        new = advance(model, h[:2], L, cs)
        d0, d1 = ref.float() - h[:2].float(), new.float() - h[:2].float()
        rel = float(((d1 - d0) ** 2).sum() / (d0 ** 2).sum())
        del L0, ref, new, d0, d1
        h = advance(model, h, L, cs) if cfg["seq"] else nxt
        del nxt
        if ev is not None:
            ev[args.recipe] = E.step(model, ev[args.recipe], L, ecs)
        cref = {} if args.check_ref else None
        packed = pack_layer(L, lay, li, nc, cref)
        if cref is not None:
            os.makedirs(os.path.join(args.out, "check"), exist_ok=True)
            torch.save(cref, os.path.join(args.out, "check", f"{li}.pt"))
        packed["in_norm"] = L["in_norm"][ro].contiguous()
        packed["post_norm"] = L["post_norm"][ro].contiguous()
        torch.save(packed, os.path.join(args.out, f"{li}.pt"))
        if args.save_ref or li < args.keep_ref:
            os.makedirs(os.path.join(args.out, "ref"), exist_ok=True)
            torch.save(L, os.path.join(args.out, "ref", f"{li}.pt"))
        nbytes = sum(b.numel() for g in GROUPS for b in packed[g])
        elems = sum(k * n for k, n in conf.dims.values())
        stats.append({"layer": li, "bpw": nbytes * 8 / elems, "bytes": nbytes, "rel_err": rel, "seconds": time.time() - t0})
        layout.update(lay)
        del L, packed
        gc.collect()
        if ev is not None:
            for n, c in comps.items():
                ev[n] = c.advance(model, ev[n], li, ecs)
            stats[-1]["seconds"] = time.time() - t0
        sh.release(rest)
        np.savez_compressed(os.path.join(args.out, "layout.npz"), **layout)
        save_state(li)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(json.dumps(stats[-1]), f"peak_rss={rss:.1f}GiB disk={disk_pct(args.out):.1f}%", flush=True)
        if rss > args.max_ram_gib:
            raise SystemExit(f"host RAM above {args.max_ram_gib} GiB; stopping")
        if disk_pct(args.out) > args.max_disk_pct:
            raise SystemExit(f"disk above {args.max_disk_pct}%; stopping")
    sh.wait()
    if stop == conf.nl:
        del h
        gc.collect()
        nw = sh.get("model.norm.weight")
        raw_head = sh.get("lm_head.weight")
        hw = None if args.eval_only else head_table(raw_head, args.head_fmt)
        if ev is not None:
            streams = {"bf16": (ev["bf16"], nw, raw_head)}
            if not args.eval_only:
                streams[args.recipe] = (ev[args.recipe], nw, hw)
            for n, c in comps.items():
                streams[n] = (ev[n], *c.head())
            ref_p = os.path.join(args.out, "bf16_logprobs.pt") if args.save_ref_logprobs else ""
            res = {"repo": args.repo, "recipe": args.recipe, "streams": E.score_streams(model, streams, batch, emeta, ref_p)}
            json.dump(res, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
            print(json.dumps(res), flush=True)
            del streams
        del raw_head
        gc.collect()
        if not args.eval_only:
            emb = torch.load(os.path.join(args.out, "emb.pt"))
            torch.save({"emb": emb, "norm": nw[ro].contiguous(), "head": hw[:, ro].contiguous()}, os.path.join(args.out, "tables.pt"))
        sh.release([])
    if args.eval_only:
        return
    meta = {"repo": args.repo, "rev": args.rev, "recipe": args.recipe, "cores": nc, "layers": stop, "total_layers": conf.nl,
            "target_bpw": args.target_bpw, "calib_windows": args.calib_windows, "head_fmt": args.head_fmt,
            "awq_cols": args.awq_cols, "down_block": args.down_block,
            "downloaded_bytes": sh.downloaded, "peak_shard_bytes": sh.peak, "stats": stats}
    if cfg.get("err"):
        meta.update(err_from=args.err_from, boost_layers=args.boost_layers, boost_gain=args.boost_gain,
                    layer_weights=[round(float(w), 4) for w in lw])
    json.dump(meta, open(os.path.join(args.out, "packed.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
