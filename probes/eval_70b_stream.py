"""Stream the bake-off evaluation sets through a 70B model one layer at a time.

Used by pack_70b_stream.py to measure the exact BF16 baseline on the same
512-token WikiText, suite and 2,048-token held-out sets that
decode_llama_card.py scores on the card, and to measure KL divergence of
compressed streams against that baseline.
"""
from __future__ import annotations

import gc
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from bakeoff_8b import build_eval


def eval_batch(tok, eval_text, held_text="", held_windows=8):
    batch, meta = build_eval(tok, open(eval_text).read())
    if not held_text:
        return batch, meta
    cw = 256
    ids = tok(open(held_text).read()[: held_windows * cw * 8], add_special_tokens=False)["input_ids"]
    assert len(ids) >= held_windows * cw
    held = torch.tensor([[tok.bos_token_id] + ids[i * cw:(i + 1) * cw] for i in range(held_windows)])
    T = max(batch.shape[1], held.shape[1])
    pad = lambda b: F.pad(b, (0, T - b.shape[1]), value=tok.eos_token_id)
    return torch.cat([pad(batch), pad(held)]), meta + [("held", 1, cw + 1)] * held_windows


def step(model, h, L, cs, n=4):
    return torch.cat([model.mlp_half(model.attn_half(h[i:i + n], L, cs), L) for i in range(0, h.shape[0], n)])


class PackedStream:
    """Advances eval activations through an already packed model in its permuted order."""

    def __init__(self, path, cfg):
        self.path, self.cfg = path, cfg
        self.nc = json.load(open(os.path.join(path, "packed.json")))["cores"]
        self.lay = dict(np.load(os.path.join(path, "layout.npz")))

    def embed(self, batch):
        t = torch.load(os.path.join(self.path, "tables.pt"), mmap=True)
        return t["emb"][batch].clone()

    def advance(self, model, h, li, cs):
        import stack_matmul as S
        from decode_8b_card import GROUPS, fuse, unfuse_index
        d = torch.load(os.path.join(self.path, f"{li}.pt"), mmap=True)
        L = {"in_norm": d["in_norm"], "post_norm": d["post_norm"]}
        for g, projs in GROUPS.items():
            a = fuse([self.lay[f"{li}.{p}.a"] for p in projs], self.nc)
            w = S.unpack_matrix([t.numpy() for t in d[g]], a)
            widths = [self.cfg.dims[p][1] for p in projs]
            idx = unfuse_index(widths, self.nc)
            off = 0
            for p, n in zip(projs, widths):
                L[p] = w[:, idx[off:off + n]].T.to(torch.bfloat16).contiguous()
                off += n
            del w
            if g == "o":
                h = torch.cat([model.attn_half(h[i:i + 4], L, cs) for i in range(0, h.shape[0], 4)])
                L = {"post_norm": L["post_norm"]}
            gc.collect()
        h = torch.cat([model.mlp_half(h[i:i + 4], L) for i in range(0, h.shape[0], 4)])
        del L, d
        gc.collect()
        return h

    def head(self):
        t = torch.load(os.path.join(self.path, "tables.pt"), mmap=True)
        return t["norm"], t["head"]


def score_streams(model, streams, batch, meta, save_ref="", chunk=64):
    """streams: {name: (h, norm, head)}; the first stream is the BF16 reference."""
    names = list(streams)
    acc = {n: dict(ppl=0.0, ppl_n=0, held=0.0, held_n=0, suite={}, kl=0.0, top1=0, kl_n=0, hkl=0.0, htop1=0, hkl_n=0) for n in names}
    store = []
    for bi, (kind, s, e) in enumerate(meta):
        for c0 in range(s, e, chunk):
            c1 = min(e, c0 + chunk)
            tgt = batch[bi, c0:c1]
            ref = None
            for n in names:
                h, nw, hw = streams[n]
                lp = F.log_softmax(model.logits(h[bi, c0 - 1:c1 - 1], nw, hw), -1)
                nll = float(-lp.gather(1, tgt[:, None]).sum())
                a = acc[n]
                if kind in ("ppl", "held"):
                    a[kind] += nll
                    a[kind + "_n"] += c1 - c0
                else:
                    a["suite"][kind] = a["suite"].get(kind, 0.0) + nll / (e - s)
                if ref is None:
                    ref = lp
                    if save_ref:
                        store.append(lp.to(torch.bfloat16))
                    continue
                pre = "h" if kind == "held" else ""
                a[pre + "kl"] += float((ref.exp() * (ref - lp)).sum())
                a[pre + "top1"] += int((ref.argmax(-1) == lp.argmax(-1)).sum())
                a[pre + "kl_n"] += c1 - c0
    if save_ref:
        torch.save({"batch": batch, "meta": meta, "logprobs": torch.cat(store)}, save_ref)
    out = {}
    for n in names:
        a = acc[n]
        r = {"ppl": math.exp(a["ppl"] / a["ppl_n"]), "ppl_tokens": a["ppl_n"],
             "suite_nll": float(np.mean(list(a["suite"].values()))), "suite": a["suite"]}
        if a["kl_n"]:
            r.update(kl_vs_bf16=a["kl"] / a["kl_n"], top1_agree=a["top1"] / a["kl_n"])
        if a["held_n"]:
            r["held"] = {"ppl": math.exp(a["held"] / a["held_n"]), "tokens": a["held_n"]}
            if a["hkl_n"]:
                r["held"].update(kl_vs_bf16=a["hkl"] / a["hkl_n"], top1_agree=a["htop1"] / a["hkl_n"])
        out[n] = r
    return out
