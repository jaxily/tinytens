"""Card 0 full 64-layer Qwen3.8-27B decode check against reference.py.

Streams one card-layout layer at a time. Same hybrid path as test_layer_card.py:
ttnn.matmul for projections, new kernels for DeltaNet and gated-attention pieces,
decoder RMSNorm and attention softmax on the host.

usage:
  TT_VISIBLE_DEVICES=0 python models/qwen38/test_full_card.py --tokens 12 --gen 4
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ttnn  # noqa: E402
from reference import PREFIX, Qwen38Ref, rms_norm  # noqa: E402
from test_kernels_card import rel  # noqa: E402
from test_layer_card import Runner, attn_layer, delta_layer, load_layer  # noqa: E402
from eval_card_layout_cpu import HeadRows  # noqa: E402

PROMPT = "The capital of France is Paris. The capital of Germany is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "weights/qwen38_27b_src"))
    ap.add_argument("--packed", default=os.path.join(ROOT, "weights/qwen38_27b_55bpw_card"))
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--gen", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    ids = tok(PROMPT)["input_ids"][: a.tokens]
    ref = Qwen38Ref(a.src)
    emb = HeadRows(os.path.join(a.packed, "embed.safetensors"),
                   tuple(ref.W.get(PREFIX + "embed_tokens.weight", torch.bfloat16).shape))
    head = HeadRows(os.path.join(a.packed, "lm_head.safetensors"),
                    tuple(ref.W.get("lm_head.weight", torch.bfloat16).shape))
    norm = ref.W.get(PREFIX + "norm.weight")

    def embed(tok_ids):
        return torch.from_numpy(emb.rows(np.asarray(tok_ids))).float()

    def logits_of(h):
        hn = rms_norm(h, norm, ref.eps)
        vocab = head.N
        out = torch.empty(vocab)
        for r0 in range(0, vocab, 8192):
            blk = torch.from_numpy(head.rows(np.arange(r0, min(vocab, r0 + 8192))))
            out[r0:r0 + blk.shape[0]] = blk @ hn
        return out

    # CPU reference on the same dequantised card-layout weights
    xs = embed(ids)
    gold_states = []
    t0 = time.time()
    for i in range(ref.n_layers):
        w = load_layer(a.packed, i, ref)
        st = ref.new_state()[i]
        xs = torch.stack([ref.layer_step(xs[t], i, w, st, t) for t in range(xs.shape[0])])
        del w
    gold_logits = torch.stack([logits_of(x) for x in xs])
    t_ref = time.time() - t0
    print("reference done", round(t_ref, 1), flush=True)

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    run = Runner(dev)
    states = [dict(conv=torch.zeros(10240, 3), S=torch.zeros(48, 128, 128), k=[], v=[]) for _ in range(ref.n_layers)]

    def forward_tokens(hs, pos0):
        cur = hs
        for i in range(ref.n_layers):
            w = load_layer(a.packed, i, ref)
            out = []
            for j in range(cur.shape[0]):
                if ref.layer_types[i] == "linear_attention":
                    out.append(delta_layer(run, ref, cur[j], w, states[i], i))
                else:
                    out.append(attn_layer(run, ref, cur[j], w, states[i], i, pos0 + j))
            cur = torch.stack(out)
            run.wcache.clear()
            del w
            gc.collect()
            if i % 16 == 15:
                print("card layer", i, flush=True)
        return cur

    try:
        t1 = time.time()
        got = forward_tokens(embed(ids), 0)
        t_prefill = time.time() - t1
        card_logits = torch.stack([logits_of(x) for x in got])
        hidden_err = [rel(got[t].numpy(), xs[t].numpy()) for t in range(got.shape[0])]
        logit_err = [rel(card_logits[t].numpy(), gold_logits[t].numpy()) for t in range(got.shape[0])]
        agree = int((card_logits.argmax(-1) == gold_logits.argmax(-1)).sum())

        # greedy continuation, one token at a time, timed
        gen_card, gen_gold = [], []
        nxt = int(card_logits[-1].argmax())
        gold_next = int(gold_logits[-1].argmax())
        pos = len(ids)
        t2 = time.time()
        for _ in range(a.gen):
            gen_card.append(nxt)
            h = forward_tokens(embed([nxt]), pos)
            nxt = int(logits_of(h[0]).argmax())
            pos += 1
        t_gen = time.time() - t2
    finally:
        ttnn.close_mesh_device(dev)

    # gold greedy from reference logits path, recomputed simply by teacher forcing card tokens? 
    # Compare generated tokens against reference greedy by running reference decode separately below.
    res = dict(
        prompt_tokens=len(ids),
        hidden_rel_err_per_token=hidden_err,
        hidden_max_rel_err=max(hidden_err),
        logits_rel_err_per_token=logit_err,
        logits_max_rel_err=max(logit_err),
        top1_agree=agree,
        top1_total=int(card_logits.shape[0]),
        card_next=int(card_logits[-1].argmax()),
        ref_next=int(gold_logits[-1].argmax()),
        card_next_text=tok.decode([int(card_logits[-1].argmax())]),
        ref_next_text=tok.decode([int(gold_logits[-1].argmax())]),
        generated_ids=gen_card,
        generated_text=tok.decode(gen_card),
        prefill_s=round(t_prefill, 2),
        gen_s=round(t_gen, 2),
        gen_tokens=a.gen,
        decode_tok_s=round(a.gen / t_gen, 4) if t_gen else None,
        note="Includes host layer loading, host RMSNorm/softmax and per-op dispatch. Not a fused decode rate.",
    )
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
