"""Verify models/qwen38/reference.py against Hugging Face transformers.

Builds the HF text model on the meta device (no weight allocation), then
materialises one decoder layer at a time from the safetensors shards, runs the
prompt through it token by token with a DynamicCache (so DeltaNet layers take
the recurrent decode path after the first token), records every layer output,
and frees the layer.  The reference is then run the same way and compared.

usage: verify_hf.py --src weights/qwen38_27b_src [--layers 8] [--prompt "..."] [--out out.json]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from models.qwen38.reference import PREFIX, Qwen38Ref, ShardedWeights  # noqa: E402


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def hf_layer_outputs(src, ids, n_layers, dtype):
    from transformers import AutoConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding)

    cfg = AutoConfig.from_pretrained(src).text_config
    cfg._attn_implementation = "eager"
    W = ShardedWeights(src)
    with torch.device("meta"):
        rot = Qwen3_5TextRotaryEmbedding(cfg)
    rot = Qwen3_5TextRotaryEmbedding(cfg)  # buffers computed on CPU
    outs = {i: [] for i in range(n_layers)}
    x_tokens = [r.to(dtype) for r in W.rows(PREFIX + "embed_tokens.weight", ids)]
    for i in range(n_layers):
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(cfg, i)
        sd = {k: v.to(dtype) for k, v in W.layer(i, dtype).items()}
        missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
        assert not unexpected, unexpected
        assert all("rotary" in m for m in missing), missing
        cache = DynamicCache(config=cfg)
        new = []
        with torch.no_grad():
            for t, x in enumerate(x_tokens):
                h = x.view(1, 1, -1)
                pos = torch.full((3, 1, 1), t, dtype=torch.long)
                pe = rot(h, pos)
                y = layer(h, position_embeddings=pe, attention_mask=None,
                          position_ids=torch.tensor([[t]]), past_key_values=cache, use_cache=True)
                new.append(y.view(-1).float().clone())
        outs[i] = torch.stack(new)
        x_tokens = [v.to(dtype) for v in new]
        del layer, sd, cache
        gc.collect()
        print(f"hf layer {i} ({cfg.layer_types[i]}) done, peak rss {rss_gib():.2f} GiB", flush=True)
    return outs, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--prompt", default="The capital of France is Paris, and the capital of Germany is")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dtype = getattr(torch, a.dtype)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    ids = tok(a.prompt)["input_ids"]
    print("tokens", len(ids), ids, flush=True)
    t0 = time.time()
    hf, cfg = hf_layer_outputs(a.src, ids, a.layers, dtype)
    t_hf = time.time() - t0

    ref = Qwen38Ref(a.src, dtype)
    rec = {}
    t0 = time.time()
    ref.forward(ids, n_layers=a.layers, logits=False, record=rec)
    t_ref = time.time() - t0

    rows = []
    for i in range(a.layers):
        h, r = hf[i], rec[i]
        diff = (h - r).abs()
        rel = diff.max() / h.abs().max()
        cos = torch.nn.functional.cosine_similarity(h.flatten(), r.flatten(), dim=0)
        rows.append(dict(layer=i, type=cfg.layer_types[i], max_abs=diff.max().item(),
                         max_rel=rel.item(), mean_abs=diff.mean().item(), cos=cos.item(),
                         hf_absmax=h.abs().max().item()))
        print(json.dumps(rows[-1]), flush=True)
    res = dict(prompt=a.prompt, tokens=ids, dtype=a.dtype, layers=rows,
               worst_max_rel=max(r["max_rel"] for r in rows),
               t_hf_s=t_hf, t_ref_s=t_ref, peak_rss_gib=rss_gib(),
               transformers=__import__("transformers").__version__)
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
