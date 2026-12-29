"""Greedy generations for Round 4, with optional BFP8 embeddings and lm_head.

Saved layer files may carry folded in_norm/post_norm weights. Weights stay on disk
and are re-read per token to keep host RAM low.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bakeoff_8b import DEFAULT_SNAP, SUITE, chat_ids  # noqa: E402
from generate_8b import step  # noqa: E402
from llama_stream import Llama  # noqa: E402
from round4_8b import bfp8_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prompts", default="factual,math,code,json")
    ap.add_argument("--bfp8-head", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    m = Llama(args.snap)
    wanted = args.prompts.split(",")
    items = [(n, chat_ids(tok, p)) for n, p, _ in SUITE if n in wanted]
    B, P = len(items), max(len(s) for _, s in items)
    ids = torch.full((B, P), tok.eos_token_id, dtype=torch.long)
    valid = torch.zeros(B, P + args.tokens, dtype=torch.bool)
    for i, (_, s) in enumerate(items):
        ids[i, P - len(s):] = torch.tensor(s)
        valid[i, P - len(s):] = True
    emb = m.W.get("model.embed_tokens.weight")
    nw, hw = m.head()
    if args.bfp8_head:
        emb = bfp8_table(emb, "rows")
        hw = bfp8_table(hw, "kn")
    norms = [(m.W.get(f"model.layers.{i}.input_layernorm.weight"), m.W.get(f"model.layers.{i}.post_attention_layernorm.weight")) for i in range(m.nl)]
    caches = [dict() for _ in range(m.nl)]
    gen = []
    t0 = time.time()
    cur, off = ids, 0
    for t in range(args.tokens):
        h = emb[cur]
        cs = m.rope(cur.shape[1], off)
        for i in range(m.nl):
            if args.weights:
                L = dict(torch.load(os.path.join(args.weights, f"{i}.pt"), mmap=True))
                L.setdefault("in_norm", norms[i][0])
                L.setdefault("post_norm", norms[i][1])
            else:
                L = m.layer(i)
            h = step(m, h, L, cs, caches[i], valid)
            del L
        nxt = m.logits(h[:, -1:], nw, hw)[:, 0].argmax(-1)
        gen.append(nxt)
        off += cur.shape[1]
        cur = nxt[:, None]
        if (t + 1) % 8 == 0:
            print(f"{args.recipe} token {t + 1}/{args.tokens} {time.time() - t0:.0f}s", flush=True)
    G = torch.stack(gen, 1)
    out = {}
    for i, (n, _) in enumerate(items):
        seq = G[i].tolist()
        for stop in (128001, 128008, 128009):
            if stop in seq:
                seq = seq[:seq.index(stop)]
        out[n] = tok.decode(seq)
        print(f"[{n}] {out[n]!r}", flush=True)
    json.dump({"recipe": args.recipe, "tokens": args.tokens, "bfp8_head": args.bfp8_head,
               "seconds": time.time() - t0, "samples": out}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
