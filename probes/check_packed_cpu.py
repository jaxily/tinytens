"""Teacher-forced CPU reference for a packed model, one layer resident at a time.

Unpacks the compressed bytes written by pack_70b_stream.py and compares the CPU
logits with card logits saved by decode_llama_card.py --save-logits. The residual
stream stays in the packed (permuted) order throughout.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_matmul as S  # noqa: E402
from bfp import pcc  # noqa: E402
from decode_8b_card import GROUPS, fuse, unfuse_index  # noqa: E402
from decode_llama_card import Config  # noqa: E402
from llama_stream import Llama  # noqa: E402


class PackedLlama(Llama):
    def __init__(self, cfg):
        self.cfg, self.dtype = cfg.cfg, torch.bfloat16
        self.nh, self.nkv, self.hd, self.eps, self.nl = cfg.nh, cfg.nkv, cfg.hd, cfg.eps, cfg.nl
        self.inv_freq = cfg.inv_freq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--logits", required=True)
    ap.add_argument("--prompts", default="", help="comma-separated subset; empty means all")
    ap.add_argument("--tokens", type=int, default=16, help="compare this many generated positions per prompt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = Config(os.path.join(args.packed, "config.json"))
    meta = json.load(open(os.path.join(args.packed, "packed.json")))
    nc = meta["cores"]
    lay = dict(np.load(os.path.join(args.packed, "layout.npz")))
    card = torch.load(args.logits)
    names = [n for n in card if not args.prompts or n in args.prompts.split(",")]
    seqs = {n: card[n]["ids"][:args.tokens] for n in names}
    full = [card[n]["prompt"] + seqs[n][:-1] for n in names]
    T = max(map(len, full))
    ids = torch.zeros(len(names), T, dtype=torch.long)
    for i, f in enumerate(full):
        ids[i, :len(f)] = torch.tensor(f)
    m = PackedLlama(cfg)
    tab = torch.load(os.path.join(args.packed, "tables.pt"), mmap=True)
    h = tab["emb"][ids]
    cs = m.rope(T)
    t0 = time.time()
    for li in range(cfg.nl):
        d = torch.load(os.path.join(args.packed, f"{li}.pt"), mmap=True)
        L = {"in_norm": d["in_norm"], "post_norm": d["post_norm"]}
        for g, projs in GROUPS.items():
            a = fuse([lay[f"{li}.{p}.a"] for p in projs], nc)
            w = S.unpack_matrix([t.numpy() for t in d[g]], a)
            widths = [cfg.dims[p][1] for p in projs]
            idx = unfuse_index(widths, nc)
            off = 0
            for p, n in zip(projs, widths):
                L[p] = w[:, idx[off:off + n]].T.to(torch.bfloat16).contiguous()
                off += n
            del w
            if g == "o":
                h = m.attn_half(h, L, cs)
                L = {"post_norm": L["post_norm"]}
            gc.collect()
        h = m.mlp_half(h, L)
        del L, d
        gc.collect()
        if li % 10 == 9:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            print(f"layer {li} {time.time() - t0:.0f}s peak_rss={rss:.1f}GiB", flush=True)
    res = {"packed": os.path.basename(args.packed.rstrip("/")), "tokens": args.tokens, "agreement": {}}
    hits = tot = 0
    for i, n in enumerate(names):
        s = len(card[n]["prompt"]) - 1
        x = m.norm(h[i, s:s + len(seqs[n])], tab["norm"]).float()
        head = tab["head"]
        ref = torch.cat([x @ head[j:j + 8192].float().T for j in range(0, head.shape[0], 8192)], 1)
        c = card[n]["logits"][:len(seqs[n])].float()
        same = ref.argmax(-1) == torch.tensor(seqs[n])
        hits += int(same.sum()); tot += len(same)
        res["agreement"][n] = dict(top1=float(same.float().mean()), matched=int(same.sum()), total=len(same),
                                   pcc=float(np.mean([pcc(a, b) for a, b in zip(c, ref)])),
                                   first_pcc=pcc(c[0], ref[0]), first_match=bool(same[0]))
    res["matched"], res["total"] = hits, tot
    res["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    res["seconds"] = time.time() - t0
    print(json.dumps(res), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
