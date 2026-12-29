"""Step 2: Llama-3.1-8B quality bake-off with reconstructed BFP weights.

All contenders share one streaming pass over the decoder: each layer is loaded
once, quantized per recipe with tt-metal's own BFP packer, and every recipe's
hidden states are advanced through that layer. Embeddings, norms and the
lm_head stay BF16 for every recipe. This isolates weight-compression error;
activations and math run in BF16 on CPU.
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
from bfp import (  # noqa: E402
    FMT_INDEX, PROJS, assemble, assign, assign_bytes, gptq_bfp2, gptq_protected,
    project_70b, qdq, qdq_bfp2_mse, rot_k, tile_pcc, unrot_k,
)
from llama_stream import Llama  # noqa: E402

DEFAULT_SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/"
    "a2856192dd7c25b842431f39c179a6c2c2f627d1"
)
MLP = ["gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]

SUITE = [
    ("factual", "What is the capital of Australia, and why was it chosen?",
     "Canberra is the capital of Australia. It was chosen as a compromise between Sydney and Melbourne."),
    ("math", "A shop sells pens for $3 each. Maya buys 7 pens and pays with a $50 bill. How much change does she get? Show your steps.",
     "7 pens cost $21 in total. Subtracting that from $50 leaves $29 in change."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively.",
     "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
    ("json", "Extract name, age and city as JSON: Alice, 34, lives in Lisbon and works as an engineer.",
     '{"name": "Alice", "age": 34, "city": "Lisbon"}'),
    ("reasoning", "All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops Lazzies? Explain briefly.",
     "Yes. Since every Bloop is a Razzie and every Razzie is a Lazzie, every Bloop is a Lazzie."),
    ("science", "Explain in two sentences why the sky appears blue.",
     "Sunlight is scattered by air molecules. Shorter blue wavelengths scatter much more than red ones, so the sky looks blue."),
]


def chat_ids(tok, prompt):
    s = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + prompt
         + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return tok(s, add_special_tokens=False)["input_ids"]


def uniform(w, f):
    return np.full(w.numel() // 1024, FMT_INDEX[f], np.int8)


def kn(w):
    return w.float().T.contiguous()


def hf(w):
    return w.T.to(torch.bfloat16).contiguous()


def build_eval(tok, text, n_win=2, win=256):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    seqs, meta = [], []
    for i in range(n_win):
        s = [tok.bos_token_id] + ids[i * win:(i + 1) * win]
        seqs.append(s)
        meta.append(("ppl", 1, len(s)))
    for name, p, a in SUITE:
        pre = chat_ids(tok, p)
        ans = tok(a, add_special_tokens=False)["input_ids"]
        s = pre + ans
        seqs.append(s)
        meta.append((name, len(pre), len(s)))
    T = max(map(len, seqs))
    batch = torch.full((len(seqs), T), tok.eos_token_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        batch[i, :len(s)] = torch.tensor(s)
    return batch, meta


def cov(x):
    x = x.reshape(-1, x.shape[-1]).float()
    # Drop the first token of each window, which carries large sink activations.
    return (x.T @ x) / x.shape[0]


def choose_ct_threshold(model, target, cache):
    if os.path.exists(cache):
        return float(json.load(open(cache))["threshold"])
    scores = []
    for i in range(model.nl):
        L = model.layer(i)
        for p, _ in PROJS:
            scores.append(tile_pcc(*(lambda w: (w, qdq(w, "bfp2")))(kn(L[p]))).numpy())
        del L
    s = np.concatenate(scores)
    frac2 = (4.5 - target) / 2.0
    t = float(np.quantile(s, 1 - frac2))
    json.dump({"threshold": t, "target_bpw": target}, open(cache, "w"))
    return t


class Budget:
    def __init__(self):
        self.b = {p: 0 for p, _ in PROJS}
        self.e = {p: 0 for p, _ in PROJS}
        self.c = {f: 0 for f in FMT_INDEX}

    def add(self, p, w, a):
        if a is None:
            self.b[p] += w.numel() * 2
        else:
            self.b[p] += assign_bytes(a)
            for f, i in FMT_INDEX.items():
                self.c[f] += int((a == i).sum())
        self.e[p] += w.numel()

    def summary(self):
        by = {p: self.b[p] * 8 / self.e[p] for p in self.b}
        b70, g70 = project_70b(by)
        tot = sum(self.c.values()) or 1
        return {"bpw_8b": sum(self.b.values()) * 8 / sum(self.e.values()), "bpw_70b_body": b70,
                "gb_70b_bf16_head": g70, "gb_70b_bfp8_head": project_70b(by, 8.5)[1],
                "tiles": {f: v / tot for f, v in self.c.items() if v}, "bpw_by_proj": by}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--eval-text", required=True)
    ap.add_argument("--calib-text", default=None)
    ap.add_argument("--calib-windows", type=int, default=8)
    ap.add_argument("--ct-target", type=float, default=3.05)
    ap.add_argument("--recipes", default="bf16,bfp4,mixed,ct,hadamard,mse,gptq")
    ap.add_argument("--damp", type=float, default=1.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="", help="comma list of recipes whose weights are written to --save-dir")
    ap.add_argument("--save-dir", default="")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t_start = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.snap)
    model = Llama(args.snap)
    recipes = args.recipes.split(",")
    assert recipes[0] == "bf16"
    batch, meta = build_eval(tok, open(args.eval_text).read())
    emb = model.W.get("model.embed_tokens.weight")
    h = {r: emb[batch].clone() for r in recipes}
    need_cal = any(r.startswith(("gptq", "prot")) for r in recipes)
    hc = None
    if need_cal:
        cids = tok(open(args.calib_text).read(), add_special_tokens=False)["input_ids"]
        cw = 256
        cb = torch.tensor([[tok.bos_token_id] + cids[i * cw:(i + 1) * cw] for i in range(args.calib_windows)])
        hc = emb[cb].clone()
    del emb
    gc.collect()
    cs = model.rope(batch.shape[1])
    ccs = model.rope(hc.shape[1]) if need_cal else None

    thr = None
    if "ct" in recipes:
        t0 = time.time()
        thr = choose_ct_threshold(model, args.ct_target, os.path.join(os.path.dirname(args.out), "ct_threshold.json"))
        print(f"ct threshold {thr:.4f} ({time.time() - t0:.0f}s)", flush=True)

    budgets = {r: Budget() for r in recipes}
    times = {r: 0.0 for r in recipes}
    save = [s for s in args.save.split(",") if s]
    for s in save:
        os.makedirs(os.path.join(args.save_dir, s), exist_ok=True)

    for li in range(model.nl):
        L0 = model.layer(li)
        tl = time.time()
        K = {p: kn(L0[p]) for p, _ in PROJS}
        q4 = {p: qdq(K[p], "bfp4") for p in K}
        H = {}
        if need_cal:
            def tap(name, x):
                H[name] = cov(x[:, 1:])
            hc = model.attn_half(hc, L0, ccs, tap)
            hc = model.mlp_half(hc, L0, tap)
        for r in recipes:
            t0 = time.time()
            L = dict(L0)
            put = lambda p, q, a: (L.__setitem__(p, hf(q)), budgets[r].add(p, K[p], a))
            if r == "bf16":
                for p in K:
                    budgets[r].add(p, K[p], None)
            elif r == "bfp4":
                for p in K:
                    put(p, q4[p], uniform(K[p], "bfp4"))
            elif r == "ct":
                for p in K:
                    qs = {"bfp2": qdq(K[p], "bfp2"), "bfp4": q4[p], "bfp8": qdq(K[p], "bfp8")}
                    a = assign({f: tile_pcc(K[p], qs[f]) for f in ("bfp2", "bfp4")}, thr)
                    put(p, assemble(qs, a), a)
                    del qs
            elif r.startswith("prot"):
                # prot<pct>[_down]: BFP4 attention, GPTQ-BFP2 MLP with the top pct% input channels at BFP4.
                spec, _, only = r[4:].partition("_")
                for p in ATTN:
                    put(p, q4[p], uniform(K[p], "bfp4"))
                for p in MLP:
                    hp = H["d" if p == "down_proj" else "gu"]
                    frac = 0.0 if (only == "down" and p != "down_proj") else int(spec) / 100
                    if frac == 0:
                        q = H.get(("g", p))
                        if q is None:
                            q = H[("g", p)] = gptq_bfp2(K[p], hp, damp=args.damp)
                        a = uniform(K[p], "bfp2")
                    else:
                        q, a = gptq_protected(K[p], hp, frac, damp=args.damp)
                    put(p, q, a)
                    del q
            else:
                for p in ATTN:
                    put(p, q4[p], uniform(K[p], "bfp4"))
                for p in MLP:
                    w = K[p]
                    if r == "mixed":
                        q = qdq(w, "bfp2")
                    elif r == "hadamard":
                        q = unrot_k(qdq(rot_k(w, 32), "bfp2"), 32)
                    elif r == "mse":
                        q = qdq_bfp2_mse(w)
                    elif r == "gptq":
                        q = H.get(("g", p))
                        if q is None:
                            q = H[("g", p)] = gptq_bfp2(w, H["d" if p == "down_proj" else "gu"], damp=args.damp)
                    else:
                        raise ValueError(r)
                    put(p, q, uniform(w, "bfp2"))
                    del q
            h[r] = model.mlp_half(model.attn_half(h[r], L, cs), L)
            if r in save and r != "bf16":
                torch.save({p: L[p] for p, _ in PROJS}, os.path.join(args.save_dir, r, f"{li}.pt"))
            times[r] += time.time() - t0
            del L
        del L0, K, q4, H
        gc.collect()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"layer {li:02d} {time.time() - tl:5.1f}s peak_rss={rss:.1f}GiB", flush=True)

    nw, hw = model.head()
    results = {}
    ref = None
    for r in recipes:
        per = {}
        ppl_nll, ppl_n, kl, agree, n = 0.0, 0, 0.0, 0.0, 0
        store = []
        for bi, (name, s, e) in enumerate(meta):
            lp = F.log_softmax(model.logits(h[r][bi, s - 1:e - 1], nw, hw), -1)
            tgt = batch[bi, s:e]
            nll = -lp.gather(1, tgt[:, None])[:, 0]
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
        res.update({
            "ppl": math.exp(ppl_nll / ppl_n), "suite_nll": float(np.mean(list(per.values()))), "suite": per,
            "kl_vs_bf16": kl / n if n else 0.0, "top1_agree": agree / n if n else 1.0, "seconds": times[r],
        })
        results[r] = res
        print(f"{r:9s} bpw={res['bpw_8b']:.2f} 70B={res['gb_70b_bf16_head']:.1f}GB ppl={res['ppl']:.2f} "
              f"suite={res['suite_nll']:.3f} kl={res['kl_vs_bf16']:.3f} top1={res['top1_agree']:.3f} t={times[r]:.0f}s", flush=True)
    out = {"ct_threshold": thr, "gptq_damp": args.damp if need_cal else None, "ppl_tokens": ppl_n, "total_seconds": time.time() - t_start,
           "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "recipes": results}
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
