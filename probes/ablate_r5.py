"""Per-layer sensitivity ablation of a saved compressed recipe (default r4_down).

For every decoder layer one stream runs BF16 everywhere except that layer, which
uses the saved compressed weights. The resulting KL against BF16 is that layer's
isolated damage. Additional streams restore one whole half (attention or MLP)
across all layers. Calibration text is used so the evaluation windows stay held out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bakeoff_8b import ATTN, DEFAULT_SNAP, MLP, cov, kn  # noqa: E402
from bfp import qdq, qdq_bfp2_mse  # noqa: E402
from llama_stream import Llama  # noqa: E402


def rel(a, b):
    a, b = a.float(), b.float()
    return float(((a - b) ** 2).sum() / (b ** 2).sum().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--weights", default="weights/r4_down")
    ap.add_argument("--text", default="data/wiki_train.txt")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    m = Llama(args.snap)
    ids = tok(open(args.text).read(), add_special_tokens=False)["input_ids"]
    cw = 256
    batch = torch.tensor([[tok.bos_token_id] + ids[i * cw:(i + 1) * cw] for i in range(args.windows)])
    emb = m.W.get("model.embed_tokens.weight")
    e = emb[batch].clone()
    del emb
    keys = ["ref", "full", "no_attn", "no_mlp"] + [f"L{i}" for i in range(m.nl)]
    h = {k: e.clone() for k in keys}
    cs = m.rope(batch.shape[1])
    local = []
    t0 = time.time()
    for li in range(m.nl):
        L0 = m.layer(li)
        S = dict(L0)
        S.update(torch.load(os.path.join(args.weights, f"{li}.pt")))
        X = {}
        a0 = m.attn_half(h["ref"], L0, cs, lambda n, x: X.__setitem__(n, x[:, 1:].reshape(-1, x.shape[-1]).float()))
        b0 = m.mlp_half(a0, L0, lambda n, x: X.__setitem__(n, x[:, 1:].reshape(-1, x.shape[-1]).float()))
        a1 = m.attn_half(h["ref"], S, cs)
        b1 = m.mlp_half(a0, S)
        row = {"layer": li,
               "attn_rel": rel(a1.float() - h["ref"].float(), a0.float() - h["ref"].float()),
               "mlp_rel": rel(b1.float() - a0.float(), b0.float() - a0.float())}
        # BFP2 -> BFP4 gain per projection, normalised by that projection's output energy.
        for p, src in (("q_proj", "qkv"), ("k_proj", "qkv"), ("v_proj", "qkv"), ("o_proj", "o"),
                       ("gate_proj", "gu"), ("up_proj", "gu"), ("down_proj", "d")):
            w = kn(L0[p])
            x = X[src][::4]
            y = x @ w
            e2 = rel(x @ qdq_bfp2_mse(w), y)
            e4 = rel(x @ qdq(w, "bfp4"), y)
            row[p] = {"bfp2": e2, "bfp4": e4}
            del w, y
        local.append(row)
        for k in keys:
            if k == "ref":
                h[k] = b0
                continue
            if k == "full" or k == f"L{li}":
                h[k] = m.mlp_half(m.attn_half(h[k], S, cs), S)
            elif k == "no_attn":
                h[k] = m.mlp_half(m.attn_half(h[k], L0, cs), S)
            elif k == "no_mlp":
                h[k] = m.mlp_half(m.attn_half(h[k], S, cs), L0)
            elif int(k[1:]) < li:
                h[k] = m.mlp_half(m.attn_half(h[k], L0, cs), L0)
            else:
                h[k] = b0
        del L0, S, X, a0, b0, a1, b1
        print(f"layer {li:02d} {time.time() - t0:.0f}s", flush=True)
    nw, hw = m.head()
    tgt = batch[:, 1:].reshape(-1)

    def lp(x):
        return F.log_softmax(m.logits(x[:, :-1].reshape(-1, x.shape[-1]), nw, hw), -1)
    ref = lp(h["ref"])
    pr = ref.exp()
    out = {}
    for k in keys:
        l = ref if k == "ref" else lp(h[k])
        nll = float(-l.gather(1, tgt[:, None]).mean())
        out[k] = {"kl": float((pr * (ref - l)).sum(-1).mean()), "nll": nll}
        del l
    json.dump({"weights": args.weights, "windows": args.windows, "streams": out, "local": local}, open(args.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
