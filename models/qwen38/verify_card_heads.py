"""Low-memory check of card-layout embedding and lm_head against BF16. No device."""
import json, os, sys
import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference import PREFIX, ShardedWeights
from eval_card_layout_cpu import HeadRows

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
packed = os.path.join(ROOT, "weights/qwen38_27b_55bpw_card")
W = ShardedWeights(os.path.join(ROOT, "weights/qwen38_27b_src"))
out = {}
for dst, name in (("embed", PREFIX + "embed_tokens.weight"), ("lm_head", "lm_head.weight")):
    fh = safe_open(os.path.join(W.root, W.map[name]), "pt")
    sl = fh.get_slice(name)
    N, K = sl.get_shape()
    hr = HeadRows(os.path.join(packed, f"{dst}.safetensors"), (N, K))
    se = sr = 0.0
    step = 4096
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        ref = sl[r0:r1].float().numpy()
        dec = hr.rows(np.arange(r0, r1))
        se += float(((dec - ref) ** 2).sum())
        sr += float((ref ** 2).sum())
    out[dst] = (se / sr) ** 0.5
    print(dst, out[dst], flush=True)
    del hr
json.dump(out, open(os.path.join(ROOT, "out/qwen38/verify_card_heads.json"), "w"), indent=1)
