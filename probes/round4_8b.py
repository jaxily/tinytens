"""Round 4: activation-aware scaling, finer per-tile protection and BFP8 head/embeddings.

Every recipe is solved to the same Llama-3.3-70B body budget (--target-bpw).
Evaluation windows are identical to bakeoff_8b.py and round3_8b.py.

Recipes
  r4_awq   r3_fold allocation plus AWQ-style per-input-channel scaling. The scale
           for q/k/v and gate/up is folded into the preceding RMSNorm weight, and
           the scale for down_proj is folded into up_proj's output columns.
  r4_tile  r4_awq with individual 32x32 tile protection on down_proj as well,
           quota-balanced across the 8 DRAM banks.
  r4_mix   r4_tile plus a global residual-channel order (folded into every tensor
           that touches the residual stream), hidden-unit ordering by gate weight
           magnitude, MSE-tuned BFP4 rounding, a gate gain correction folded into
           post_norm, and a rebalanced gate/up/down budget.
  r4_gate  r4_mix with more of the budget on gate_proj.
  r4_down  r4_mix with more of the budget on down_proj.
  r4_q     r4_mix that moves half of q_proj's BFP4 tiles into the MLP.

Saved weights are stored in the original channel order with the folded scales
applied. Layout files record the channel orders needed to pack them for hardware.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bakeoff_8b import ATTN, DEFAULT_SNAP, MLP, Budget, build_eval, cov, hf, kn, uniform  # noqa: E402
from bfp import (  # noqa: E402
    E70, FMT_INDEX, PROJS, bfp_row, project_70b, protect_rows, qdq, qdq_bfp2_mse, tern_mse, to_tiles,
)
from llama_stream import Llama  # noqa: E402
from round3_8b import BIAS, balance_mlp_layout, bank_bytes, channel_protected, gptq_bfp4, projection_dims  # noqa: E402

RECIPES = {
    "r4_awq": dict(awq=True, down_tiles=False, mix=False, bias=BIAS, attn="gptq"),
    "r4_tile": dict(awq=True, down_tiles=True, mix=False, bias=BIAS, attn="gptq"),
    "r4_mix": dict(awq=True, down_tiles=True, mix=True, bias={"gate_proj": 1.0, "up_proj": 1.0, "down_proj": 1.0}, attn="mse"),
    "r4_gate": dict(awq=True, down_tiles=True, mix=True, bias={"gate_proj": 1.4, "up_proj": 1.0, "down_proj": 0.8}, attn="mse"),
    "r4_down": dict(awq=True, down_tiles=True, mix=True, bias={"gate_proj": 0.9, "up_proj": 1.0, "down_proj": 1.3}, attn="mse"),
    "r4_q": dict(awq=True, down_tiles=True, mix=True, bias={"gate_proj": 1.2, "up_proj": 1.0, "down_proj": 1.0}, attn="mse", q_share=0.5),
}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def bfp4_mse(x):
    """BFP4 with the shared exponent chosen for minimum squared error."""
    g = x.reshape(-1, 16)
    a = g.abs()
    e = torch.floor(torch.log2(a.amax(-1, keepdim=True).clamp_min(1e-30)))
    s = torch.sign(g)
    best = berr = None
    for d in (-1, 0):
        st = torch.exp2(e + d - 2)
        q = s * torch.round(a / st).clamp(max=7) * st
        err = ((q - g) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, berr = q, err
        else:
            m = err < berr
            best = torch.where(m, q, best)
            berr = torch.where(m, err, berr)
    return best.reshape(x.shape)


def gptq_tiles(w, h, t4, damp=1.5, block=128, mse4=False):
    """GPTQ with a per-32x32-tile choice of BFP4 or MSE-BFP2 rounding."""
    k, n = w.shape
    W = w.float().clone()
    H = h.float().clone()
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1
    W[dead] = 0
    idx = torch.arange(k)
    H[idx, idx] += damp * torch.diag(H).mean()
    Hi = torch.cholesky_inverse(torch.linalg.cholesky(H))
    del H
    Hinv = torch.linalg.cholesky(Hi, upper=True)
    del Hi
    Q = torch.empty_like(W)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        Wb = W[i1:i2].clone()
        E = torch.empty_like(Wb)
        Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            r = i1 + i
            if r % 32 == 0:
                cols = t4[r // 32].nonzero()[:, 0]
                ci = (cols[:, None] * 32 + torch.arange(32)).reshape(-1)
                full = cols.numel() == n // 32
            row = Wb[i]
            if full:
                q = bfp4_mse(row) if mse4 else bfp_row(row, 3)
            else:
                q = tern_mse(row.view(-1, 16)).view(-1)
                if ci.numel():
                    q[ci] = bfp4_mse(row[ci]) if mse4 else bfp_row(row[ci], 3)
            Q[r] = q
            err = (row - q) / Hb[i, i]
            if i + 1 < i2 - i1:
                Wb[i + 1:].addr_(Hb[i, i + 1:], err, alpha=-1)
            E[i] = err
        if i2 < k:
            W[i2:].addmm_(Hinv[i1:i2, i2:].T, E, alpha=-1)
    return Q


def tile_scores(w, dh, out_w=None):
    gain = ((qdq_bfp2_mse(w) - w) ** 2 - (qdq(w, "bfp4") - w) ** 2) * dh[:, None]
    if out_w is not None:
        gain = gain * out_w[None]
    return to_tiles(gain).sum(1).view(w.shape[0] // 32, w.shape[1] // 32)


def select_tiles(score, keep, banks=0):
    kt, nt = score.shape
    t4 = torch.zeros(kt, nt, dtype=torch.bool)
    if not banks:
        t4.view(-1)[score.view(-1).topk(keep).indices] = True
        return t4
    per = nt // banks
    for b in range(banks):
        kb = keep // banks + (1 if b < keep % banks else 0)
        sb = score[:, b * per:(b + 1) * per].reshape(-1)
        m = torch.zeros(sb.numel(), dtype=torch.bool)
        m[sb.topk(kb).indices] = True
        t4[:, b * per:(b + 1) * per] = m.view(kt, per)
    return t4


def tiled(w, h, keep, damp, mse4=False, banks=0, out_w=None, tile_order=False):
    k, n = w.shape
    kt = k // 32
    dh = torch.diag(h)
    score = tile_scores(w, dh, out_w)
    t4 = select_tiles(score, keep, banks)
    imp = dh * (w ** 2).sum(1)
    inner = torch.argsort(imp.view(kt, 32), dim=1, descending=True)
    rows = torch.arange(kt)
    if tile_order:
        rows = torch.argsort(imp.view(kt, 32).sum(1), descending=True)
    order = (inner[rows] + rows[:, None] * 32).reshape(-1)
    qs = gptq_tiles(w[order], h[order][:, order], t4[rows], damp=damp, mse4=mse4)
    q = torch.empty_like(w)
    q[order] = qs
    a = np.where(t4.numpy(), FMT_INDEX["bfp4"], FMT_INDEX["bfp2"]).astype(np.int8)
    return q, a


def awq_scale(ws, x, fmt="bfp2"):
    """Grid-search alpha for s_j = act_j^alpha / w_j^(1-alpha) over matrices sharing input x."""
    act = x.abs().mean(0).clamp_min(1e-5)
    wsc = torch.cat([w for w in ws], 1).abs().mean(1).clamp_min(1e-8)
    refs = [x @ w for w in ws]
    norms = [float((r ** 2).sum()) for r in refs]
    quant = qdq_bfp2_mse if fmt == "bfp2" else (lambda w: qdq(w, "bfp4"))

    def loss(s):
        tot = 0.0
        for w, r, nm in zip(ws, refs, norms):
            q = quant(w * s[:, None]) / s[:, None]
            tot += float(((x @ q - r) ** 2).sum()) / nm
        return tot

    best_s, best_a, best = torch.ones_like(act), None, loss(torch.ones_like(act))
    base = best
    for al in ALPHAS:
        s = (act ** al) / (wsc ** (1 - al))
        s = s / (s.max() * s.min()).sqrt()
        s = s.clamp(0.1, 10.0)
        l = loss(s)
        if l < best:
            best_s, best_a, best = s, al, l
    return best_s, best_a, base, best


def scale_cov(h, s):
    inv = 1.0 / s
    return h * inv[:, None] * inv[None]


def plan(recipe, nl, dims, target):
    cfg = RECIPES[recipe]

    def build(sc):
        out = {}
        for li in range(nl):
            depth = 1.15 - 0.3 * li / (nl - 1)
            for p in MLP:
                k, n = dims[p]
                tot = (k // 32) if (p == "down_proj" and not cfg["down_tiles"]) else (k // 32) * (n // 32)
                frac = min(1.0, sc * cfg["bias"][p] * depth)
                out[(li, p)] = (min(tot, int(math.floor(frac * tot + 1e-9))), tot)
        return out

    def bpw(pl):
        by = {p: 4.5 for p in ATTN}
        if "q_share" in cfg:
            k, n = dims["q_proj"]
            tot = (k // 32) * (n // 32)
            by["q_proj"] = 2.5 + 2.0 * int(cfg["q_share"] * tot) / tot
        for p in MLP:
            by[p] = 2.5 + 2.0 * sum(pl[(li, p)][0] / pl[(li, p)][1] for li in range(nl)) / nl
        return project_70b(by)[0]

    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if bpw(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    pl = build(lo)
    assert bpw(pl) <= target
    return pl


def bfp8_table(w, layout):
    """Quantize a [vocab, hidden] table to BFP8 in the given hardware layout."""
    out = torch.empty_like(w)
    step = 8192
    for i in range(0, w.shape[0], step):
        c = w[i:i + step].float()
        if layout == "kn":
            out[i:i + step] = qdq(c.T.contiguous(), "bfp8").T.to(w.dtype)
        else:
            out[i:i + step] = qdq(c.contiguous(), "bfp8").to(w.dtype)
    return out


def residual_order(model, hc, ccs):
    """One global order of residual channels by activation-weighted MLP input energy."""
    glob = torch.zeros(model.cfg["hidden_size"])
    h = hc
    for li in range(model.nl):
        L = model.layer(li)
        h1 = model.attn_half(h, L, ccs)
        x = model.norm(h1, L["post_norm"])[:, 1:].float()
        dh = (x ** 2).mean((0, 1))
        e = (L["gate_proj"].float() ** 2).sum(0) + (L["up_proj"].float() ** 2).sum(0)
        s = dh * e
        glob += s / s.mean()
        h = model.mlp_half(h1, L)
        del L
    o = torch.argsort(glob, descending=True)
    # Spread the ordered 32-wide tiles across the 8 banks so down/o outputs stay balanced.
    t = o.view(-1, 32)
    T = t.shape[0]
    perm = torch.arange(T).view(-1, 8).T.reshape(-1)
    return t[perm].reshape(-1)


def evaluate(model, h, batch, meta, nw, hw, ref=None):
    per, store = {}, []
    ppl_nll, ppl_n, kl, agree, n = 0.0, 0, 0.0, 0.0, 0
    for bi, (name, s, e) in enumerate(meta):
        lp = F.log_softmax(model.logits(h[bi, s - 1:e - 1], nw, hw), -1)
        nll = -lp.gather(1, batch[bi, s:e][:, None])[:, 0]
        if name == "ppl":
            ppl_nll += float(nll.sum())
            ppl_n += nll.numel()
        else:
            per[name] = float(nll.mean())
        if ref is None:
            store.append(lp)
        else:
            rl = ref[bi]
            kl += float((rl.exp() * (rl - lp)).sum())
            agree += float((rl.argmax(-1) == lp.argmax(-1)).sum())
            n += lp.shape[0]
    return {"ppl": math.exp(ppl_nll / ppl_n), "suite_nll": float(np.mean(list(per.values()))), "suite": per,
            "kl_vs_bf16": kl / n if n else 0.0, "top1_agree": agree / n if n else 1.0}, store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", required=True)
    ap.add_argument("--calib-text", required=True)
    ap.add_argument("--calib-windows", type=int, default=8)
    ap.add_argument("--recipes", default="r4_awq,r4_tile,r4_mix")
    ap.add_argument("--target-bpw", type=float, default=3.30)
    ap.add_argument("--damp", type=float, default=1.5)
    ap.add_argument("--attn-damp", type=float, default=1.0)
    ap.add_argument("--bfp8-head", action="store_true", help="use BFP8 embeddings and lm_head for every compressed recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--save", default="")
    ap.add_argument("--layout-dir", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t_start = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    model = Llama(args.snap)
    cands = args.recipes.split(",")
    save = [s for s in args.save.split(",") if s]
    dims = projection_dims(model)
    plans = {r: plan(r, model.nl, dims, args.target_bpw) for r in cands}
    batch, meta = build_eval(tok, open(args.eval_text).read())
    emb = model.W.get("model.embed_tokens.weight")
    h = {"bf16": emb[batch].clone()}
    cids = tok(open(args.calib_text).read(), add_special_tokens=False)["input_ids"]
    cw = 256
    cb = torch.tensor([[tok.bos_token_id] + cids[i * cw:(i + 1) * cw] for i in range(args.calib_windows)])
    hc = emb[cb].clone()
    if args.bfp8_head:
        e8 = bfp8_table(emb, "rows")
        start = e8[batch].clone()
        del e8
    else:
        start = h["bf16"]
    for r in cands:
        h[r] = start.clone()
    del emb, start
    gc.collect()
    cs, ccs = model.rope(batch.shape[1]), model.rope(hc.shape[1])

    rorder = None
    if any(RECIPES[r]["mix"] for r in cands):
        t0 = time.time()
        rorder = residual_order(model, hc[:8], ccs)
        print(f"residual order {time.time() - t0:.0f}s", flush=True)

    budgets = {r: Budget() for r in ["bf16"] + cands}
    times = {r: 0.0 for r in cands}
    layout = {r: {} for r in cands}
    alphas = {r: [] for r in cands}
    os.makedirs(args.layout_dir, exist_ok=True)
    for r in save:
        os.makedirs(os.path.join(args.save_dir, r), exist_ok=True)
    ident = torch.arange(model.cfg["hidden_size"])

    for li in range(model.nl):
        L0 = model.layer(li)
        tl = time.time()
        K = {p: kn(L0[p]) for p, _ in PROJS}
        H, X = {}, {}

        def tap(name, x):
            xx = x[:, 1:].reshape(-1, x.shape[-1]).float()
            H[name] = cov(xx)
            X[name] = xx[:: max(1, xx.shape[0] // 512)].clone()
        hc = model.attn_half(hc, L0, ccs, tap)
        hc = model.mlp_half(hc, L0, tap)
        for p in K:
            budgets["bf16"].add(p, K[p], None)
        h["bf16"] = model.mlp_half(model.attn_half(h["bf16"], L0, cs), L0)

        # Shared AWQ searches.
        s_qkv, a_qkv, _, _ = awq_scale([K["q_proj"], K["k_proj"], K["v_proj"]], X["qkv"], "bfp4")
        s_gu, a_gu, _, _ = awq_scale([K["gate_proj"], K["up_proj"]], X["gu"])
        s_d, a_d, _, _ = awq_scale([K["down_proj"]], X["d"])
        cache = {}

        for r in cands:
            cfg = RECIPES[r]
            t0 = time.time()
            L = dict(L0)
            lay = layout[r]
            ro = rorder if cfg["mix"] else ident
            mse4 = cfg["mix"]

            def put(p, q, a2d, k_order=None, n_order=None):
                L[p] = hf(q)
                budgets[r].add(p, K[p], a2d.ravel())
                lay[f"{li}.{p}.a"] = a2d
                if k_order is not None:
                    lay[f"{li}.{p}.k"] = k_order.numpy().astype(np.int32)
                if n_order is not None:
                    lay[f"{li}.{p}.n"] = n_order.numpy().astype(np.int32)

            # Attention.
            L["in_norm"] = (L0["in_norm"].float() / s_qkv).to(L0["in_norm"].dtype)
            akey = (cfg["attn"], cfg["mix"])
            if akey not in cache:
                aq = {}
                Hq = scale_cov(H["qkv"], s_qkv)
                for p in ATTN:
                    w = K[p] if p == "o_proj" else K[p] * s_qkv[:, None]
                    hh = H["o"] if p == "o_proj" else Hq
                    if p == "o_proj":
                        w = w[:, ro]
                    else:
                        w, hh = w[ro], hh[ro][:, ro]
                    if cfg["attn"] == "gptq":
                        q = gptq_bfp4(w, hh, args.attn_damp)
                    elif cfg["attn"] == "mse":
                        q = bfp4_mse(w)
                    else:
                        q = qdq(w, "bfp4")
                    o = torch.empty_like(q)
                    if p == "o_proj":
                        o[:, ro] = q
                    else:
                        o[ro] = q
                    aq[p] = o
                cache[akey] = aq
            for p in ATTN:
                k, n = K[p].shape
                if p == "q_proj" and "q_share" in cfg:
                    wq = (K[p] * s_qkv[:, None])[ro]
                    Hq2 = scale_cov(H["qkv"], s_qkv)[ro][:, ro]
                    qq, aq2 = tiled(wq, Hq2, int(cfg["q_share"] * (k // 32) * (n // 32)), args.attn_damp, True, banks=8)
                    oq = torch.empty_like(qq)
                    oq[ro] = qq
                    put(p, oq, aq2, k_order=ro)
                    continue
                a2d = uniform(K[p], "bfp4").reshape(k // 32, n // 32)
                if cfg["mix"]:
                    put(p, cache[akey][p], a2d, **({"n_order": ro} if p == "o_proj" else {"k_order": ro}))
                else:
                    put(p, cache[akey][p], a2d)

            # MLP inputs in the scaled domain.
            G = K["gate_proj"] * s_gu[:, None]
            U = K["up_proj"] * s_gu[:, None] / s_d[None]
            D = K["down_proj"] * s_d[:, None]
            Hg = scale_cov(H["gu"], s_gu)
            Hd = scale_cov(H["d"], s_d)
            G, U, D = G[ro], U[ro], D[:, ro]
            Hg = Hg[ro][:, ro]

            # Hidden-unit order.
            imp = torch.diag(Hd) * (D ** 2).sum(1)
            dorder = torch.argsort(imp, descending=True)
            if cfg["mix"]:
                # Group hidden units of similar gate magnitude inside each 32-wide tile.
                gm = G.abs().mean(0)
                blocks = dorder.view(-1, 128)
                inner = torch.argsort(gm[blocks], dim=1)
                dorder = blocks.gather(1, inner).reshape(-1)
            Gp, Up, Dp = G[:, dorder], U[:, dorder], D[dorder]
            Hdp = Hd[dorder][:, dorder]

            gain = 1.0
            if cfg["mix"]:
                # Pre-scale gate so the ternary rounder's shrinkage is compensated.
                q0 = qdq_bfp2_mse(Gp)
                xs = (X["gu"] / s_gu)[:, ro]
                y, yq = xs @ Gp, xs @ q0
                gain = min(1.12, max(1.0, 1.0 + 0.5 * (float((yq * y).sum() / (yq * yq).sum()) - 1.0)))
                del q0, y, yq
                Up = Up / gain
                Gp = Gp.clone()
                # The norm carries gain, so gate sees x*gain; up is divided by gain to cancel it.
            L["post_norm"] = (L0["post_norm"].float() / s_gu * gain).to(L0["post_norm"].dtype)

            qg, ag = tiled(Gp, Hg, plans[r][(li, "gate_proj")][0], args.damp, mse4, tile_order=cfg["mix"])
            qu, au = tiled(Up, Hg, plans[r][(li, "up_proj")][0], args.damp, mse4, tile_order=cfg["mix"])
            kd = plans[r][(li, "down_proj")][0]
            if cfg["down_tiles"]:
                qd, ad = tiled(Dp, Hdp, kd, args.damp, mse4, banks=8)
            else:
                k_, n_ = Dp.shape
                t4 = torch.zeros(k_ // 32, n_ // 32, dtype=torch.bool)
                t4[:kd] = True
                qd = gptq_tiles(Dp, Hdp, t4, args.damp)
                ad = np.where(t4.numpy(), FMT_INDEX["bfp4"], FMT_INDEX["bfp2"]).astype(np.int8)

            def back_gu(q):
                o = torch.empty_like(q)
                o[ro[:, None], dorder[None]] = q
                return o
            od = torch.empty_like(qd)
            od[dorder[:, None], ro[None]] = qd
            kk = ro if cfg["mix"] else None
            put("gate_proj", back_gu(qg), ag, k_order=kk, n_order=dorder)
            put("up_proj", back_gu(qu), au, k_order=kk, n_order=dorder)
            put("down_proj", od, ad, k_order=dorder, n_order=kk)
            balance_mlp_layout(lay, li)
            alphas[r].append({"qkv": a_qkv, "gu": a_gu, "d": a_d, "gain": gain})

            h[r] = model.mlp_half(model.attn_half(h[r], L, cs), L)
            if r in save:
                torch.save({p: L[p] for p in [p for p, _ in PROJS] + ["in_norm", "post_norm"]},
                           os.path.join(args.save_dir, r, f"{li}.pt"))
            times[r] += time.time() - t0
            del L, G, U, D, Gp, Up, Dp, qg, qu, qd, od, Hg, Hd, Hdp
        del L0, K, H, X, cache
        gc.collect()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"layer {li:02d} {time.time() - tl:5.1f}s peak_rss={rss:.1f}GiB", flush=True)
        if rss > 16:
            raise SystemExit("host RAM above 16 GiB; stopping")

    nw, hw = model.head()
    results = {}
    base, ref = evaluate(model, h["bf16"], batch, meta, nw, hw)
    results["bf16"] = {**budgets["bf16"].summary(), **base}
    hw8 = bfp8_table(hw, "kn") if args.bfp8_head else hw
    for r in cands:
        lay = layout[r]
        if RECIPES[r]["mix"]:
            lay["residual_order"] = rorder.numpy().astype(np.int32)
        np.savez_compressed(os.path.join(args.layout_dir, f"{r}.npz"), **lay)
        ev, _ = evaluate(model, h[r], batch, meta, nw, hw8, ref)
        res = budgets[r].summary()
        pk = {p: 0 for p, _ in PROJS}
        dr = {p: 0 for p, _ in PROJS}
        el = {p: 0 for p, _ in PROJS}
        for li in range(model.nl):
            for p, _ in PROJS:
                a = lay[f"{li}.{p}.a"]
                b = bank_bytes(a)
                pk[p] += int(b.sum()); dr[p] += int(b.max()) * 8; el[p] += a.size * 1024
        sb, sg = project_70b({p: dr[p] * 8 / el[p] for p in dr}, 8.5)
        res.update(ev)
        res.update({"seconds": times[r], "packed_8b_bytes": sum(pk.values()), "sharded_8b_bytes": sum(dr.values()),
                    "sharded_bpw_70b": sb, "sharded_gb_70b_bfp8_head": sg, "awq": alphas[r],
                    "bfp4_share_by_layer": {p: [round(plans[r][(i, p)][0] / plans[r][(i, p)][1], 4) for i in range(model.nl)] for p in MLP}})
        results[r] = res
    for r, res in results.items():
        print(f"{r:9s} bpw={res['bpw_8b']:.3f} 70b_bpw={res['bpw_70b_body']:.3f} 70B_bfp8head={res['gb_70b_bfp8_head']:.2f}GB "
              f"ppl={res['ppl']:.2f} suite={res['suite_nll']:.3f} kl={res['kl_vs_bf16']:.3f} top1={res['top1_agree']:.3f}", flush=True)
    json.dump({"target_70b_bpw": args.target_bpw, "calib_windows": args.calib_windows, "bfp8_head": args.bfp8_head,
               "gptq_damp": args.damp, "attn_damp": args.attn_damp, "total_seconds": time.time() - t_start,
               "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "recipes": results},
              open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
