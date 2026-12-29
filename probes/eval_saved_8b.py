"""Score saved per-layer weights with BF16 or BFP8 embeddings and lm_head."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bakeoff_8b import DEFAULT_SNAP, build_eval  # noqa: E402
from llama_stream import Llama  # noqa: E402
from round4_8b import bfp8_table, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", required=True)
    ap.add_argument("--models", required=True, help="name=dir,name=dir; empty dir means BF16 weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    m = Llama(args.snap)
    batch, meta = build_eval(tok, open(args.eval_text).read())
    models = dict(s.split("=", 1) for s in args.models.split(","))
    emb = m.W.get("model.embed_tokens.weight")
    e16 = emb[batch].clone()
    e8 = bfp8_table(emb, "rows")[batch].clone()
    del emb
    h = {"ref": e16.clone()}
    for n in models:
        h[n + "/bf16head"] = e16.clone()
        h[n + "/bfp8head"] = e8.clone()
    cs = m.rope(batch.shape[1])
    for li in range(m.nl):
        L0 = m.layer(li)
        h["ref"] = m.mlp_half(m.attn_half(h["ref"], L0, cs), L0)
        for n, d in models.items():
            L = dict(L0)
            if d:
                L.update(torch.load(os.path.join(d, f"{li}.pt")))
            for k in ("bf16head", "bfp8head"):
                key = f"{n}/{k}"
                h[key] = m.mlp_half(m.attn_half(h[key], L, cs), L)
            del L
        del L0
    nw, hw = m.head()
    hw8 = bfp8_table(hw, "kn")
    base, ref = evaluate(m, h["ref"], batch, meta, nw, hw)
    res = {"ref": base}
    for key in h:
        if key == "ref":
            continue
        res[key], _ = evaluate(m, h[key], batch, meta, nw, hw8 if key.endswith("bfp8head") else hw, ref)
        r = res[key]
        print(f"{key:24s} ppl={r['ppl']:.3f} suite={r['suite_nll']:.3f} kl={r['kl_vs_bf16']:.3f} top1={r['top1_agree']:.3f}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
