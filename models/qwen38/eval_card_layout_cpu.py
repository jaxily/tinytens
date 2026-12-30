"""CPU greedy/KL check of the card-layout Qwen3.8-27B pack against BF16.

Decodes the bank-ordered streams in weights/qwen38_27b_55bpw_card and runs the
same teacher-forced comparison as eval_packed_cpu.py. Host only; no ttnn.
Embedding and lm_head rows are decoded a chunk at a time so the full fp32
tables are never materialised.

usage:
  python models/qwen38/eval_card_layout_cpu.py --out out/qwen38/eval_card_layout_cpu.json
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
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_card_layout as C  # noqa: E402
import eval_packed_cpu as E  # noqa: E402
from pack_qwen38 import is_proj  # noqa: E402
from reference import PREFIX, Qwen38Ref, rms_norm  # noqa: E402
from verify_card_layout import decode_matrix  # noqa: E402


def weights(ref, i, packed):
    w = ref.W.layer(i, torch.bfloat16)
    if packed is None:
        return w
    with safe_open(os.path.join(packed, f"layer{i}.fmt.safetensors"), "pt") as h:
        fm = {k: h.get_tensor(k).numpy() for k in h.keys()}
    path = os.path.join(packed, f"layer{i}.safetensors")
    for name, t in list(w.items()):
        if name in fm and is_proj(name, t):
            w_kn = decode_matrix(path, name, fm[name])
            w[name] = torch.from_numpy(np.ascontiguousarray(w_kn.T)).to(torch.bfloat16)
    return w


class HeadRows:
    """Random access to HF rows of a BFP8 card-layout matrix stored as [K, N]."""

    def __init__(self, path, shape):
        self.N, self.K = shape  # HF [vocab, hidden]
        self.kt, self.nt = self.K // 32, self.N // 32
        self.f = safe_open(path, "pt")
        self.banks = [self.f.get_tensor(f"bank{b}").numpy() for b in range(C.BANKS)]
        self.nt_per = self.nt // C.BANKS

    def rows(self, row_ids):
        row_ids = np.asarray(row_ids, dtype=np.int64)
        out = np.empty((len(row_ids), self.K), np.float32)
        tb = C.TILE_BYTES[0]
        groups = {}
        for r, n in enumerate(row_ids):
            nt_j, col = divmod(int(n), 32)
            groups.setdefault(nt_j, []).append((r, col))
        for nt_j, items in groups.items():
            b, j = divmod(nt_j, self.nt_per)
            tiles = np.empty((self.kt, tb), np.uint8)
            for kt_i in range(self.kt):
                pos = j * self.kt + kt_i
                tiles[kt_i] = self.banks[b][pos * tb:(pos + 1) * tb]
            dec = C.unpack_tile_bytes(tiles, 0)  # [kt, 32, 32] axes [k, n]
            cols = dec.transpose(2, 0, 1).reshape(32, self.K)  # [n_in_tile, K]
            for r, col in items:
                out[r] = cols[col]
        return out


_heads = {}


def head(packed, dst, shape):
    if dst not in _heads:
        _heads[dst] = HeadRows(os.path.join(packed, f"{dst}.safetensors"), shape)
    return _heads[dst]


def embed(ref, ids, packed):
    if packed is None:
        return ref.embed_rows(ids)
    shape = tuple(ref.W.get(PREFIX + "embed_tokens.weight", torch.bfloat16).shape)
    rows = head(packed, "embed", shape).rows(np.asarray(ids))
    return torch.from_numpy(rows)


@torch.no_grad()
def run(ref, seqs, packed=None):
    xs = [embed(ref, s, packed) for s in seqs]
    for i in range(ref.n_layers):
        w = weights(ref, i, packed)
        xs = [E.seq_layer(ref, x, i, w) for x in xs]
        del w
        if i % 16 == 15:
            gc.collect()
            print("layer", i, "card" if packed else "bf16", flush=True)
    norm = ref.W.get(PREFIX + "norm.weight")
    hs = [rms_norm(x, norm, ref.eps) for x in xs]
    n = sum(h.shape[0] for h in hs)
    H = torch.cat(hs)
    vocab = ref.c["vocab_size"]
    logits = torch.empty(n, vocab)
    src_head = ref.W.get("lm_head.weight", torch.bfloat16)
    hr = head(packed, "lm_head", tuple(src_head.shape)) if packed is not None else None
    for r0 in range(0, vocab, 4096):
        if packed is None:
            blk = src_head[r0:r0 + 4096].float()
        else:
            blk = torch.from_numpy(hr.rows(np.arange(r0, min(vocab, r0 + 4096))))
        logits[:, r0:r0 + blk.shape[0]] = H @ blk.T
    return list(logits.split([h.shape[0] for h in hs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--packed", default="weights/qwen38_27b_55bpw_card")
    ap.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is")
    ap.add_argument("--wiki", default="data/wiki_test.txt")
    ap.add_argument("--wiki-tokens", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    prompt = tok(a.prompt)["input_ids"]
    cont = tok(E.BF16_CONTINUATION, add_special_tokens=False)["input_ids"]
    greedy = prompt + cont[:-1]
    wiki = tok(open(a.wiki).read())["input_ids"][: a.wiki_tokens]
    ref = Qwen38Ref(a.src)
    t0 = time.time()
    b = run(ref, [greedy, wiki], None)
    t1 = time.time()
    gc.collect()
    p = run(ref, [greedy, wiki], a.packed)
    t2 = time.time()
    s0 = len(prompt) - 1
    gb = b[0][s0:].argmax(-1).tolist()
    gp = p[0][s0:].argmax(-1).tolist()
    if gb != cont:
        print("warning: BF16 argmax differs from recorded continuation", flush=True)
    prefix = 0
    for x, y in zip(gb, gp):
        if x != y:
            break
        prefix += 1
    res = dict(
        prompt=a.prompt,
        bf16_text=tok.decode(gb),
        card_teacher_forced_text=tok.decode(gp),
        greedy_common_prefix=prefix,
        generated=len(gb),
        greedy_sequence=E.metrics(b[0][s0:], p[0][s0:]),
        wiki_tokens=len(wiki),
        wiki_ppl_bf16=E.ppl(b[1], wiki),
        wiki_ppl_card=E.ppl(p[1], wiki),
        wiki=E.metrics(b[1], p[1]),
        t_bf16_s=round(t1 - t0, 1),
        t_card_s=round(t2 - t1, 1),
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    res["wiki_ppl_change_pct"] = 100 * (res["wiki_ppl_card"] / res["wiki_ppl_bf16"] - 1)
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
