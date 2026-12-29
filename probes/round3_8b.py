"""Round 3: budget-matched per-tile BFP2/BFP4 allocation for the Llama-3.1-8B bake-off.

Every recipe is solved to the same Llama-3.3-70B body budget (--target-bpw, <= 3.25),
which fits one 32 GB P150a when the embeddings and lm_head are stored as BFP8.
Evaluation is identical to bakeoff_8b.py (same calibration and eval windows).

Recipes
  r3_edge  Layers 0 and 31 have fully BFP4 MLPs; the rest use prot-style
           importance-ordered channel protection. Stock BFP4 attention.
  r3_bias  Protection is biased toward down_proj and up_proj over gate_proj and
           mildly toward earlier layers. Attention is GPTQ-rounded BFP4.
  r3_fold  Same allocation as r3_bias but needs no runtime permutation. down_proj
           channel order is folded into the gate/up output columns, and gate/up
           promote individual activation-weighted 32x32 tiles in place. Hidden tiles
           are then reordered to balance bytes across the 8 DRAM banks.

For each recipe the exact tile assignment and channel order of every matrix are
written to <layout-dir>/<recipe>.npz so bench_compressed_matmul.py can replay it.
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
    FMT_INDEX, PROJS, bfp_row, gptq_bfp2, project_70b, protect_rows, qdq, qdq_bfp2_mse, tern_mse, to_tiles,
)
from llama_stream import Llama  # noqa: E402

BIAS = {"gate_proj": 0.55, "up_proj": 1.05, "down_proj": 1.4}


def raw_weight(recipe, li, nl, p):
    if recipe == "r3_edge":
        return None if li in (0, nl - 1) else 1.0
    if recipe in ("r3_bias", "r3_fold"):
        depth = 1.15 - 0.3 * li / (nl - 1)
        return BIAS[p] * depth
    raise ValueError(recipe)


def keep_units(recipe, p, k, n, frac):
    """Number of protected units: K-tiles (row strips) or individual 32x32 tiles."""
    if recipe == "r3_fold" and p != "down_proj":
        tot = (k // 32) * (n // 32)
    else:
        tot = k // 32
    return min(tot, int(math.floor(frac * tot + 1e-9))), tot


def projection_dims(model):
    c = model.cfg
    hdim, ff, kv = c["hidden_size"], c["intermediate_size"], model.nkv * model.hd
    return {"q_proj": (hdim, hdim), "k_proj": (hdim, kv), "v_proj": (hdim, kv), "o_proj": (hdim, hdim),
            "gate_proj": (hdim, ff), "up_proj": (hdim, ff), "down_proj": (ff, hdim)}


def plan(recipe, nl, dims, target):
    def build(s):
        out = {}
        for li in range(nl):
            for p in MLP:
                w = raw_weight(recipe, li, nl, p)
                k, n = dims[p]
                frac = 1.0 if w is None else min(1.0, s * w)
                out[(li, p)] = keep_units(recipe, p, k, n, frac)
        return out

    def bpw(pl):
        by = {p: 4.5 for p in ATTN}
        for p in MLP:
            by[p] = 2.5 + 2.0 * sum(pl[(li, p)][0] / pl[(li, p)][1] for li in range(nl)) / nl
        return project_70b(by)[0]

    lo, hi = 0.0, 2.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if bpw(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    pl = build(lo)
    assert bpw(pl) <= target
    return pl


def gptq_bfp4(w, h, damp):
    return gptq_bfp2(w, h, damp=damp, bfp4_rows=torch.ones(w.shape[0], dtype=torch.bool))


def channel_protected(w, h, keep, damp):
    """prot-style: reorder K by importance and hold the leading keep K-tiles at BFP4."""
    order, _ = protect_rows(w, torch.diag(h), 0.0)
    k, n = w.shape
    mask = torch.zeros(k, dtype=torch.bool)
    mask[:keep * 32] = True
    qs = gptq_bfp2(w[order], h[order][:, order], damp=damp, bfp4_rows=mask)
    q = torch.empty_like(w)
    q[order] = qs
    a = np.full((k // 32, n // 32), FMT_INDEX["bfp2"], np.int8)
    a[:keep] = FMT_INDEX["bfp4"]
    return q, a, order


def gptq_tiled(w, h, tiles4, damp=1.5, block=128):
    """GPTQ where each 32x32 tile independently picks BFP4 or MSE-BFP2 rounding."""
    k, n = w.shape
    W = w.float().clone()
    H = h.float().clone()
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1
    W[dead] = 0
    idx = torch.arange(k)
    H[idx, idx] += damp * torch.diag(H).mean()
    L = torch.linalg.cholesky(H)
    Hi = torch.cholesky_inverse(L)
    del L, H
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
                tm = tiles4[r // 32]
                cols = tm.nonzero()[:, 0]
                colidx = (cols[:, None] * 32 + torch.arange(32)).reshape(-1)
                use4 = colidx.numel() > 0
            row = Wb[i]
            q = tern_mse(row.view(-1, 16)).view(-1)
            if use4:
                q[colidx] = bfp_row(row[colidx], 3)
            Q[r] = q
            err = (row - q) / Hb[i, i]
            if i + 1 < i2 - i1:
                Wb[i + 1:].addr_(Hb[i, i + 1:], err, alpha=-1)
            E[i] = err
        if i2 < k:
            W[i2:].addmm_(Hinv[i1:i2, i2:].T, E, alpha=-1)
    return Q


def tile_protected(w, h, keep, damp):
    """Act-ordered GPTQ with the top-keep tiles (activation-weighted error drop) at BFP4 in place."""
    k, n = w.shape
    kt, nt = k // 32, n // 32
    dh = torch.diag(h)
    gain = ((qdq_bfp2_mse(w) - w) ** 2 - (qdq(w, "bfp4") - w) ** 2) * dh[:, None]
    score = to_tiles(gain).sum(1)
    del gain
    flat = torch.zeros(kt * nt, dtype=torch.bool)
    flat[score.topk(keep).indices] = True
    t4 = flat.view(kt, nt)
    # Act order inside each K-tile keeps every tile's membership unchanged.
    inner = torch.argsort((dh * (w ** 2).sum(1)).view(kt, 32), dim=1, descending=True)
    order = (inner + torch.arange(kt)[:, None] * 32).reshape(-1)
    qs = gptq_tiled(w[order], h[order][:, order], t4, damp=damp)
    q = torch.empty_like(w)
    q[order] = qs
    a = np.where(t4.numpy(), FMT_INDEX["bfp4"], FMT_INDEX["bfp2"]).astype(np.int8)
    return q, a


def bank_bytes(a2d, banks=8):
    sizes = np.array([1088, 576, 320, 0], dtype=np.int64)[a2d]
    return sizes.sum(0).reshape(banks, -1).sum(1)


def balance_mlp_layout(lay, li, banks=8):
    """Permute an r3_fold layer's hidden tiles so each DRAM bank holds similar bytes.

    CompressedTensor pads every bank shard to the largest one. Moving whole 32-wide
    hidden tiles of gate, up and down_proj together keeps every value and every
    BFP exponent group unchanged, so model output is identical.
    """
    g, u, d = (f"{li}.{p}" for p in MLP)
    if f"{g}.n" not in lay:
        return
    ag, au, ad = lay[g + ".a"], lay[u + ".a"], lay[d + ".a"]
    T = ag.shape[1]
    per = T // banks
    cg = (ag == FMT_INDEX["bfp4"]).sum(0).astype(np.float64)
    cu = (au == FMT_INDEX["bfp4"]).sum(0).astype(np.float64)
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
    # Pairwise swaps between the heaviest and lightest banks trim the remaining peaks.
    for metric in (cg, cu, cg, cu):
        for _ in range(T):
            tot = np.array([metric[s].sum() for s in slots])
            hi, lo = int(tot.argmax()), int(tot.argmin())
            gap = tot[hi] - tot[lo]
            if gap <= 1:
                break
            other = cu if metric is cg else cg
            pick, gain = None, 0.0
            for i, x in enumerate(slots[hi]):
                for j, y in enumerate(slots[lo]):
                    dx = metric[x] - metric[y]
                    if 0 < dx < gap:
                        g_ = min(dx, gap - dx) - 0.5 * abs(other[x] - other[y])
                        if g_ > gain:
                            pick, gain = (i, j), g_
            if pick is None:
                break
            i, j = pick
            slots[hi][i], slots[lo][j] = slots[lo][j], slots[hi][i]
    perm = np.concatenate([np.array(s) for s in slots])
    cols = (perm[:, None] * 32 + np.arange(32)).reshape(-1)
    lay[g + ".a"], lay[u + ".a"], lay[d + ".a"] = ag[:, perm], au[:, perm], ad[perm]
    lay[g + ".n"] = lay[g + ".n"][cols]
    lay[u + ".n"] = lay[u + ".n"][cols]
    lay[d + ".k"] = lay[d + ".k"][cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", required=True)
    ap.add_argument("--calib-text", required=True)
    ap.add_argument("--calib-windows", type=int, default=8)
    ap.add_argument("--recipes", default="r3_edge,r3_bias,r3_fold")
    ap.add_argument("--target-bpw", type=float, default=3.245)
    ap.add_argument("--damp", type=float, default=1.5)
    ap.add_argument("--attn-damp", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--layout-dir", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t_start = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    model = Llama(args.snap)
    cands = args.recipes.split(",")
    recipes = ["bf16"] + cands
    dims = projection_dims(model)
    plans = {r: plan(r, model.nl, dims, args.target_bpw) for r in cands}
    batch, meta = build_eval(tok, open(args.eval_text).read())
    emb = model.W.get("model.embed_tokens.weight")
    h = {r: emb[batch].clone() for r in recipes}
    cids = tok(open(args.calib_text).read(), add_special_tokens=False)["input_ids"]
    cw = 256
    cb = torch.tensor([[tok.bos_token_id] + cids[i * cw:(i + 1) * cw] for i in range(args.calib_windows)])
    hc = emb[cb].clone()
    del emb
    gc.collect()
    cs, ccs = model.rope(batch.shape[1]), model.rope(hc.shape[1])
    budgets = {r: Budget() for r in recipes}
    times = {r: 0.0 for r in recipes}
    layout = {r: {} for r in cands}
    os.makedirs(args.layout_dir, exist_ok=True)
    if args.save_dir:
        for r in cands:
            os.makedirs(os.path.join(args.save_dir, r), exist_ok=True)

    for li in range(model.nl):
        L0 = model.layer(li)
        tl = time.time()
        K = {p: kn(L0[p]) for p, _ in PROJS}
        H = {}

        def tap(name, x):
            H[name] = cov(x[:, 1:])
        hc = model.attn_half(hc, L0, ccs, tap)
        hc = model.mlp_half(hc, L0, tap)

        for p in K:
            budgets["bf16"].add(p, K[p], None)
        t0 = time.time()
        h["bf16"] = model.mlp_half(model.attn_half(h["bf16"], L0, cs), L0)
        times["bf16"] += time.time() - t0

        attn_cache = {}
        for r in cands:
            t0 = time.time()
            L = dict(L0)

            def put(p, q, a2d, k_order=None, n_order=None):
                L[p] = hf(q)
                budgets[r].add(p, K[p], a2d.ravel())
                layout[r][f"{li}.{p}.a"] = a2d
                if k_order is not None:
                    layout[r][f"{li}.{p}.k"] = k_order.numpy().astype(np.int32)
                if n_order is not None:
                    layout[r][f"{li}.{p}.n"] = n_order.numpy().astype(np.int32)

            kind = "stock" if r == "r3_edge" else "gptq"
            if kind not in attn_cache:
                attn_cache[kind] = {
                    p: (qdq(K[p], "bfp4") if kind == "stock" else gptq_bfp4(K[p], H["o" if p == "o_proj" else "qkv"], args.attn_damp))
                    for p in ATTN}
            for p in ATTN:
                k, n = K[p].shape
                put(p, attn_cache[kind][p], uniform(K[p], "bfp4").reshape(k // 32, n // 32))

            if r == "r3_fold":
                kd = plans[r][(li, "down_proj")][0]
                q, a, dorder = channel_protected(K["down_proj"], H["d"], kd, args.damp)
                put("down_proj", q, a, k_order=dorder)
                del q
                for p in ("gate_proj", "up_proj"):
                    wp = K[p][:, dorder]
                    qp, a = tile_protected(wp, H["gu"], plans[r][(li, p)][0], args.damp)
                    q = torch.empty_like(wp)
                    q[:, dorder] = qp
                    put(p, q, a, n_order=dorder)
                    del wp, qp, q
            else:
                for p in MLP:
                    keep, tot = plans[r][(li, p)]
                    hp = H["d" if p == "down_proj" else "gu"]
                    k, n = K[p].shape
                    if keep == tot:
                        q = gptq_bfp4(K[p], hp, args.damp)
                        put(p, q, uniform(K[p], "bfp4").reshape(k // 32, n // 32))
                    else:
                        q, a, order = channel_protected(K[p], hp, keep, args.damp)
                        put(p, q, a, k_order=order)
                    del q
            if r == "r3_fold":
                balance_mlp_layout(layout[r], li)
            h[r] = model.mlp_half(model.attn_half(h[r], L, cs), L)
            if args.save_dir:
                torch.save({p: L[p] for p, _ in PROJS}, os.path.join(args.save_dir, r, f"{li}.pt"))
            times[r] += time.time() - t0
            del L
        del L0, K, H, attn_cache
        gc.collect()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"layer {li:02d} {time.time() - tl:5.1f}s peak_rss={rss:.1f}GiB", flush=True)
        if li == 1 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 > 16:
            raise SystemExit("host RAM above 16 GiB; stopping")

    for r in cands:
        np.savez_compressed(os.path.join(args.layout_dir, f"{r}.npz"), **layout[r])

    nw, hw = model.head()
    results, ref = {}, None
    for r in recipes:
        per, store = {}, []
        ppl_nll, ppl_n, kl, agree, n = 0.0, 0, 0.0, 0.0, 0
        for bi, (name, s, e) in enumerate(meta):
            lp = F.log_softmax(model.logits(h[r][bi, s - 1:e - 1], nw, hw), -1)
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
        if ref is None:
            ref = store
        res = budgets[r].summary()
        res.update({"ppl": math.exp(ppl_nll / ppl_n), "suite_nll": float(np.mean(list(per.values()))), "suite": per,
                    "kl_vs_bf16": kl / n if n else 0.0, "top1_agree": agree / n if n else 1.0, "seconds": times[r]})
        if r in plans:
            res["bfp4_share_by_layer"] = {p: [round(plans[r][(i, p)][0] / plans[r][(i, p)][1], 4) for i in range(model.nl)] for p in MLP}
        results[r] = res
        print(f"{r:9s} bpw={res['bpw_8b']:.3f} 70b_bpw={res['bpw_70b_body']:.3f} 70B_bfp8head={res['gb_70b_bfp8_head']:.2f}GB "
              f"ppl={res['ppl']:.2f} suite={res['suite_nll']:.3f} kl={res['kl_vs_bf16']:.3f} top1={res['top1_agree']:.3f}", flush=True)
    json.dump({"target_70b_bpw": args.target_bpw, "gptq_damp": args.damp, "attn_damp": args.attn_damp, "ppl_tokens": ppl_n,
               "total_seconds": time.time() - t_start, "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
               "recipes": results}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
