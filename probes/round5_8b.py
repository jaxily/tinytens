"""Round 5: broader calibration, OBS tile scoring and a KL-weighted layer budget.

r4_down was calibrated on eight adjacent WikiText windows and fits those windows
far better than held-out text. Round 5 keeps the same zero-overhead folded layout
and the same <= 3.30 bpw 70B budget, and changes how the weights are chosen:

  r5_cal   r4_down with 64 calibration windows spread over WikiText-2 train and
           per-projection GPTQ damping.
  r5_obs   r5_cal plus OBS tile scoring (1 / diag(H^-1)), GPTQ-rounded attention,
           no gate gain correction and a layer budget weighted by measured KL.
  r5_seq   r5_obs with sequential calibration: each layer's Hessian comes from the
           activations of the already-compressed prefix.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bakeoff_8b import ATTN, DEFAULT_SNAP, MLP, Budget, build_eval, cov, hf, kn, uniform  # noqa: E402
from bfp import FMT_INDEX, PROJS, project_70b, qdq_bfp2_mse, tern_mse  # noqa: E402
from llama_stream import Llama  # noqa: E402
from round3_8b import balance_mlp_layout, bank_bytes, projection_dims  # noqa: E402
from round4_8b import (  # noqa: E402
    awq_scale, bfp4_mse, bfp8_table, evaluate, residual_order, scale_cov, select_tiles, tile_scores,
)

BIAS = {"gate_proj": 0.9, "up_proj": 1.0, "down_proj": 1.3}
RECIPES = {
    "r5_cal": dict(obs=False, kl=False, attn="mse", gain=True, seq=False),
    "r5_obs": dict(obs=True, kl=True, attn="gptq", gain=False, seq=False),
    "r5_seq": dict(obs=True, kl=True, attn="gptq", gain=False, seq=True),
}
DAMP = {"gate_proj": 0.3, "up_proj": 0.3, "down_proj": 1.0, "attn": 0.3}


def layer_weights(abl, nl, power=0.5):
    kl = np.array([abl["streams"][f"L{i}"]["kl"] for i in range(nl)])
    w = (kl / kl.mean()) ** power
    return np.clip(w, 0.6, 2.5)


def plan(cfg, nl, dims, target, lw):
    def build(sc):
        out = {}
        for li in range(nl):
            depth = lw[li] if cfg["kl"] else 1.15 - 0.3 * li / (nl - 1)
            for p in MLP:
                k, n = dims[p]
                tot = (k // 32) * (n // 32)
                frac = min(1.0, sc * BIAS[p] * depth)
                out[(li, p)] = (min(tot, int(math.floor(frac * tot + 1e-9))), tot)
        return out

    def bpw(pl):
        by = {p: 4.5 for p in ATTN}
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


def inverse_h(h, damp):
    H = h.clone()
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1
    i = torch.arange(H.shape[0])
    H[i, i] += damp * torch.diag(H).mean()
    return torch.cholesky_inverse(torch.linalg.cholesky(H)), dead


def gptq_inv(w, Hi, t4, block=128):
    """round4_8b.gptq_tiles starting from an already inverted Hessian."""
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
                cols = t4[r // 32].nonzero()[:, 0]
                ci = (cols[:, None] * 32 + torch.arange(32)).reshape(-1)
                full = cols.numel() == n // 32
            row = Wb[i]
            if full:
                q = bfp4_mse(row)
            else:
                q = tern_mse(row.view(-1, 16)).view(-1)
                if ci.numel():
                    q[ci] = bfp4_mse(row[ci])
            Q[r] = q
            err = (row - q) / Hb[i, i]
            if i + 1 < i2 - i1:
                Wb[i + 1:].addr_(Hb[i, i + 1:], err, alpha=-1)
            E[i] = err
        if i2 < k:
            W[i2:].addmm_(Hinv[i1:i2, i2:].T, E, alpha=-1)
    return Q


def tiled5(w, h, keep, damp, obs=False, banks=0, tile_order=True, inv=None):
    k, n = w.shape
    kt = k // 32
    dh = torch.diag(h)
    Hi, dead = inv if inv is not None else inverse_h(h, damp)
    tot = kt * (n // 32)
    if keep >= tot:
        t4 = torch.ones(kt, n // 32, dtype=torch.bool)
    else:
        score = tile_scores(w, 1.0 / torch.diag(Hi) if obs else dh)
        t4 = select_tiles(score, keep, banks)
    imp = dh * (w ** 2).sum(1)
    inner = torch.argsort(imp.view(kt, 32), dim=1, descending=True)
    rows = torch.argsort(imp.view(kt, 32).sum(1), descending=True) if tile_order else torch.arange(kt)
    order = (inner[rows] + rows[:, None] * 32).reshape(-1)
    ww = w[order]
    ww[dead[order]] = 0
    qs = gptq_inv(ww, Hi[order][:, order], t4[rows])
    q = torch.empty_like(w)
    q[order] = qs
    a = np.where(t4.numpy(), FMT_INDEX["bfp4"], FMT_INDEX["bfp2"]).astype(np.int8)
    return q, a


def collect(model, h, L, cs, names):
    """Advance h through L in chunks and return Hessians plus a 512-row sample."""
    H, X, outs = {}, {}, []
    total = h.shape[0] * (h.shape[1] - 1)
    stride = max(1, total // 512)

    def tap(name, x):
        if name not in names:
            return
        xx = x[:, 1:].reshape(-1, x.shape[-1])
        # bf16 products per 512-token chunk, accumulated in fp32.
        for j in range(0, xx.shape[0], 512):
            c = (xx[j:j + 512].T @ xx[j:j + 512]).float()
            H[name] = c if name not in H else H[name].add_(c)
        X.setdefault(name, []).append(xx[::stride].float().clone())
    for i in range(0, h.shape[0], 8):
        outs.append(model.mlp_half(model.attn_half(h[i:i + 8], L, cs, tap), L, tap))
    for n in H:
        H[n] /= total
    return torch.cat(outs), H, {n: torch.cat(v)[:512] for n, v in X.items()}


def advance(model, h, L, cs):
    return torch.cat([model.mlp_half(model.attn_half(h[i:i + 8], L, cs), L) for i in range(0, h.shape[0], 8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", required=True)
    ap.add_argument("--calib-text", required=True)
    ap.add_argument("--held-text", default="")
    ap.add_argument("--calib-windows", type=int, default=64)
    ap.add_argument("--recipes", default="r5_cal,r5_obs")
    ap.add_argument("--target-bpw", type=float, default=3.30)
    ap.add_argument("--ablation", default="out/abl5.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-dir", default="weights")
    ap.add_argument("--save", default="")
    ap.add_argument("--layout-dir", default="weights/layout")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t_start = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    model = Llama(args.snap)
    cands = args.recipes.split(",")
    save = [s for s in args.save.split(",") if s]
    dims = projection_dims(model)
    lw = layer_weights(json.load(open(args.ablation)), model.nl)
    plans = {r: plan(RECIPES[r], model.nl, dims, args.target_bpw, lw) for r in cands}
    batch, meta = build_eval(tok, open(args.eval_text).read())
    cw = 256

    def windows(path, n):
        ids = tok(open(path).read()[: n * cw * 8], add_special_tokens=False)["input_ids"]
        assert len(ids) >= n * cw
        return torch.tensor([[tok.bos_token_id] + ids[i * cw:(i + 1) * cw] for i in range(n)])
    cb = windows(args.calib_text, args.calib_windows)
    hb = windows(args.held_text, 8) if args.held_text else None
    emb = model.W.get("model.embed_tokens.weight")
    e8 = bfp8_table(emb, "rows")
    h = {"bf16": emb[batch].clone()}
    hh = {"bf16": emb[hb].clone()} if hb is not None else {}
    hc = emb[cb].clone()
    hseq = {}
    for r in cands:
        h[r] = e8[batch].clone()
        if hb is not None:
            hh[r] = e8[hb].clone()
        if RECIPES[r]["seq"]:
            hseq[r] = e8[cb].clone()
    del emb, e8
    gc.collect()
    cs, ccs = model.rope(batch.shape[1]), model.rope(hc.shape[1])
    t0 = time.time()
    ro = residual_order(model, hc[:8], ccs)
    print(f"residual order {time.time() - t0:.0f}s", flush=True)
    budgets = {r: Budget() for r in ["bf16"] + cands}
    times = {r: 0.0 for r in cands}
    layout = {r: {} for r in cands}
    os.makedirs(args.layout_dir, exist_ok=True)
    for r in save:
        os.makedirs(os.path.join(args.save_dir, r), exist_ok=True)

    for li in range(model.nl):
        L0 = model.layer(li)
        tl = time.time()
        K = {p: kn(L0[p]) for p, _ in PROJS}
        hc, H0, X0 = collect(model, hc, L0, ccs, ("qkv", "o", "gu", "d"))
        for p in K:
            budgets["bf16"].add(p, K[p], None)
        h["bf16"] = model.mlp_half(model.attn_half(h["bf16"], L0, cs), L0)
        if hh:
            hh["bf16"] = model.mlp_half(model.attn_half(hh["bf16"], L0, ccs), L0)
        scales0 = None
        for r in cands:
            cfg = RECIPES[r]
            t0 = time.time()
            if cfg["seq"]:
                _, H, X = collect(model, hseq[r], L0, ccs, ("qkv", "o", "gu", "d"))
                sc = None
            else:
                H, X, sc = H0, X0, scales0
            if sc is None:
                sc = (awq_scale([K["q_proj"], K["k_proj"], K["v_proj"]], X["qkv"], "bfp4")[0],
                      awq_scale([K["gate_proj"], K["up_proj"]], X["gu"])[0],
                      awq_scale([K["down_proj"]], X["d"])[0])
                if not cfg["seq"]:
                    scales0 = sc
            s_qkv, s_gu, s_d = sc
            L = dict(L0)
            lay = layout[r]

            def put(p, q, a2d, k_order=None, n_order=None):
                L[p] = hf(q)
                budgets[r].add(p, K[p], a2d.ravel())
                lay[f"{li}.{p}.a"] = a2d
                if k_order is not None:
                    lay[f"{li}.{p}.k"] = k_order.numpy().astype(np.int32)
                if n_order is not None:
                    lay[f"{li}.{p}.n"] = n_order.numpy().astype(np.int32)

            L["in_norm"] = (L0["in_norm"].float() / s_qkv).to(L0["in_norm"].dtype)
            Hq = scale_cov(H["qkv"], s_qkv)[ro][:, ro]
            iq = inverse_h(Hq, DAMP["attn"]) if cfg["attn"] == "gptq" else None
            for p in ATTN:
                k, n = K[p].shape
                if p == "o_proj":
                    w, hp = K[p][:, ro], H["o"]
                else:
                    w, hp = (K[p] * s_qkv[:, None])[ro], Hq
                if cfg["attn"] == "gptq":
                    q, _ = tiled5(w, hp, (k // 32) * (n // 32), DAMP["attn"], inv=None if p == "o_proj" else iq)
                else:
                    q = bfp4_mse(w)
                o = torch.empty_like(q)
                a2d = uniform(K[p], "bfp4").reshape(k // 32, n // 32)
                if p == "o_proj":
                    o[:, ro] = q
                    put(p, o, a2d, n_order=ro)
                else:
                    o[ro] = q
                    put(p, o, a2d, k_order=ro)
            del Hq, iq

            G = (K["gate_proj"] * s_gu[:, None])[ro]
            U = (K["up_proj"] * s_gu[:, None] / s_d[None])[ro]
            D = (K["down_proj"] * s_d[:, None])[:, ro]
            Hg = scale_cov(H["gu"], s_gu)[ro][:, ro]
            Hd = scale_cov(H["d"], s_d)
            imp = torch.diag(Hd) * (D ** 2).sum(1)
            dorder = torch.argsort(imp, descending=True)
            gm = G.abs().mean(0)
            blocks = dorder.view(-1, 128)
            dorder = blocks.gather(1, torch.argsort(gm[blocks], dim=1)).reshape(-1)
            Gp, Up, Dp = G[:, dorder], U[:, dorder], D[dorder]
            Hdp = Hd[dorder][:, dorder]
            del G, U, D, Hd
            gain = 1.0
            if cfg["gain"]:
                xs = (X["gu"] / s_gu)[:, ro]
                y, yq = xs @ Gp, xs @ qdq_bfp2_mse(Gp)
                gain = min(1.12, max(1.0, 1.0 + 0.5 * (float((yq * y).sum() / (yq * yq).sum()) - 1.0)))
                Up = Up / gain
            L["post_norm"] = (L0["post_norm"].float() / s_gu * gain).to(L0["post_norm"].dtype)
            ig = inverse_h(Hg, DAMP["gate_proj"])
            qg, ag = tiled5(Gp, Hg, plans[r][(li, "gate_proj")][0], DAMP["gate_proj"], cfg["obs"], inv=ig)
            qu, au = tiled5(Up, Hg, plans[r][(li, "up_proj")][0], DAMP["up_proj"], cfg["obs"], inv=ig)
            del ig
            qd, ad = tiled5(Dp, Hdp, plans[r][(li, "down_proj")][0], DAMP["down_proj"], cfg["obs"], banks=8, tile_order=False)

            def back_gu(q):
                o = torch.empty_like(q)
                o[ro[:, None], dorder[None]] = q
                return o
            od = torch.empty_like(qd)
            od[dorder[:, None], ro[None]] = qd
            put("gate_proj", back_gu(qg), ag, k_order=ro, n_order=dorder)
            put("up_proj", back_gu(qu), au, k_order=ro, n_order=dorder)
            put("down_proj", od, ad, k_order=dorder, n_order=ro)
            balance_mlp_layout(lay, li)
            del Gp, Up, Dp, qg, qu, qd, od, Hg, Hdp
            if cfg["seq"]:
                del H, X
                hseq[r] = advance(model, hseq[r], L, ccs)
            h[r] = model.mlp_half(model.attn_half(h[r], L, cs), L)
            if hh:
                hh[r] = model.mlp_half(model.attn_half(hh[r], L, ccs), L)
            if r in save:
                torch.save({p: L[p] for p in [p for p, _ in PROJS] + ["in_norm", "post_norm"]},
                           os.path.join(args.save_dir, r, f"{li}.pt"))
            times[r] += time.time() - t0
            del L
            gc.collect()
        del L0, K, H0, X0
        gc.collect()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"layer {li:02d} {time.time() - tl:5.1f}s peak_rss={rss:.1f}GiB", flush=True)
        if rss > 17:
            raise SystemExit("host RAM above 17 GiB; stopping")

    nw, hw = model.head()
    hw8 = bfp8_table(hw, "kn")
    base, ref = evaluate(model, h["bf16"], batch, meta, nw, hw)
    results = {"bf16": {**budgets["bf16"].summary(), **base}}
    if hh:
        hbase, href = evaluate_ppl(model, hh["bf16"], hb, nw, hw)
        results["bf16"]["held"] = hbase
    for r in cands:
        lay = layout[r]
        lay["residual_order"] = ro.numpy().astype(np.int32)
        np.savez_compressed(os.path.join(args.layout_dir, f"{r}.npz"), **lay)
        ev, _ = evaluate(model, h[r], batch, meta, nw, hw8, ref)
        res = budgets[r].summary()
        pk = {p: 0 for p, _ in PROJS}
        dr = {p: 0 for p, _ in PROJS}
        el = {p: 0 for p, _ in PROJS}
        for li in range(model.nl):
            for p, _ in PROJS:
                b = bank_bytes(lay[f"{li}.{p}.a"])
                pk[p] += int(b.sum()); dr[p] += int(b.max()) * 8; el[p] += lay[f"{li}.{p}.a"].size * 1024
        sb, sg = project_70b({p: dr[p] * 8 / el[p] for p in dr}, 8.5)
        res.update(ev)
        res.update({"seconds": times[r], "packed_8b_bytes": sum(pk.values()), "sharded_8b_bytes": sum(dr.values()),
                    "sharded_bpw_70b": sb, "sharded_gb_70b_bfp8_head": sg,
                    "bfp4_share_by_layer": {p: [round(plans[r][(i, p)][0] / plans[r][(i, p)][1], 4) for i in range(model.nl)] for p in MLP}})
        if hh:
            res["held"], _ = evaluate_ppl(model, hh[r], hb, nw, hw8, href)
        results[r] = res
    for r, res in results.items():
        hd = res.get("held", {})
        print(f"{r:9s} 70b_bpw={res['bpw_70b_body']:.3f} ppl={res['ppl']:.2f} suite={res['suite_nll']:.3f} "
              f"kl={res['kl_vs_bf16']:.3f} top1={res['top1_agree']:.3f} held_ppl={hd.get('ppl', 0):.2f} held_kl={hd.get('kl', 0):.3f}", flush=True)
    json.dump({"target_70b_bpw": args.target_bpw, "calib_windows": args.calib_windows, "damp": DAMP,
               "layer_weights": [round(float(x), 3) for x in lw], "total_seconds": time.time() - t_start,
               "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "recipes": results},
              open(args.out, "w"), indent=1)


def evaluate_ppl(model, h, batch, nw, hw, ref=None):
    import torch.nn.functional as F
    store, nll, kl, agree, n = [], 0.0, 0.0, 0.0, 0
    for bi in range(batch.shape[0]):
        lp = F.log_softmax(model.logits(h[bi, :-1], nw, hw), -1)
        nll += float(-lp.gather(1, batch[bi, 1:, None]).sum())
        n += lp.shape[0]
        if ref is None:
            store.append(lp)
        else:
            rl = ref[bi]
            kl += float((rl.exp() * (rl - lp)).sum())
            agree += float((rl.argmax(-1) == lp.argmax(-1)).sum())
    return {"ppl": math.exp(nll / n), "kl": kl / n, "top1": agree / n if ref is not None else 1.0, "tokens": n}, store


if __name__ == "__main__":
    main()
