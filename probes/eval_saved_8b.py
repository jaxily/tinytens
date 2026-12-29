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


def held(args, tok, m, models):
    """Score the same 256-token held-out windows that round5_8b.py --held-text uses."""
    from round5_8b import evaluate_ppl
    cw, n = 256, args.held_windows
    ids = tok(open(args.held_text).read()[: n * cw * 8], add_special_tokens=False)["input_ids"]
    assert len(ids) >= n * cw
    batch = torch.tensor([[tok.bos_token_id] + ids[i * cw:(i + 1) * cw] for i in range(n)])
    emb = m.W.get("model.embed_tokens.weight")
    e8 = bfp8_table(emb, "rows")[batch].clone()
    h = {"ref": emb[batch].clone(), **{k: e8.clone() for k in models}}
    del emb
    cs = m.rope(batch.shape[1])
    for li in range(m.nl):
        L0 = m.layer(li)
        h["ref"] = m.mlp_half(m.attn_half(h["ref"], L0, cs), L0)
        for k, d in models.items():
            L = dict(L0)
            if d:
                L.update(torch.load(os.path.join(d, f"{li}.pt")))
            h[k] = m.mlp_half(m.attn_half(h[k], L, cs), L)
            del L
        del L0
    nw, hw = m.head()
    hw8 = bfp8_table(hw, "kn")
    base, ref = evaluate_ppl(m, h["ref"], batch, nw, hw)
    res = {"ref": base}
    for k in models:
        res[k], _ = evaluate_ppl(m, h[k], batch, nw, hw8, ref)
        r = res[k]
        print(f"{k:12s} held_ppl={r['ppl']:.3f} held_kl={r['kl']:.3f} held_top1={r['top1']:.3f}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", default="")
    ap.add_argument("--held-text", default="", help="score held-out windows with a BFP8 head instead")
    ap.add_argument("--held-windows", type=int, default=8)
    ap.add_argument("--models", required=True, help="name=dir,name=dir; empty dir means BF16 weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not (args.eval_text or args.held_text):
        ap.error("pass --eval-text or --held-text")
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    m = Llama(args.snap)
    models = dict(s.split("=", 1) for s in args.models.split(","))
    if args.held_text:
        return held(args, tok, m, models)
    batch, meta = build_eval(tok, open(args.eval_text).read())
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
