"""Short greedy generations from saved reconstructed weights, streaming one layer at a time.

Keeps host RAM low: weights stay on disk and are re-read per generated token.
Prompts are left-aligned and batched with a padding mask.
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
from bakeoff_8b import DEFAULT_SNAP, SUITE, chat_ids  # noqa: E402
from llama_stream import Llama  # noqa: E402
from bfp import PROJS  # noqa: E402


def step(m, h, L, cs, cache, valid):
    B, T, H = h.shape
    x = m.norm(h, L["in_norm"])
    q = m._rot((x @ L["q_proj"].T).view(B, T, m.nh, m.hd).transpose(1, 2), cs)
    k = m._rot((x @ L["k_proj"].T).view(B, T, m.nkv, m.hd).transpose(1, 2), cs)
    v = (x @ L["v_proj"].T).view(B, T, m.nkv, m.hd).transpose(1, 2)
    past = 0
    if "k" in cache:
        past = cache["k"].shape[2]
        k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
    cache["k"], cache["v"] = k, v
    S = k.shape[2]
    qi = torch.arange(past, past + T)[:, None]
    mask = (torch.arange(S)[None] <= qi)[None, None] & valid[:, None, None, :S]
    mask = mask | (torch.arange(S)[None] == qi)[None, None]
    rep = m.nh // m.nkv
    a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask)
    h = h + a.transpose(1, 2).reshape(B, T, H) @ L["o_proj"].T
    return m.mlp_half(h, L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--weights", default="", help="directory of per-layer .pt files; empty for BF16")
    ap.add_argument("--prompts", default="factual,math,code,json")
    ap.add_argument("--tokens", type=int, default=32)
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
                L = torch.load(os.path.join(args.weights, f"{i}.pt"), mmap=True)
                L["in_norm"], L["post_norm"] = norms[i]
            else:
                L = m.layer(i)
            h = step(m, h, L, cs, caches[i], valid)
            del L
        nxt = m.logits(h[:, -1:], nw, hw)[:, 0].argmax(-1)
        gen.append(nxt)
        off += cur.shape[1]
        cur = nxt[:, None]
        print(f"{args.recipe} token {t + 1}/{args.tokens} {time.time() - t0:.0f}s", flush=True)
    G = torch.stack(gen, 1)
    out = {}
    for i, (n, _) in enumerate(items):
        seq = G[i].tolist()
        for stop in (128001, 128008, 128009):
            if stop in seq:
                seq = seq[:seq.index(stop)]
        out[n] = tok.decode(seq)
        print(f"[{n}] {out[n]!r}")
    json.dump({"recipe": args.recipe, "tokens": args.tokens, "seconds": time.time() - t0, "samples": out}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
