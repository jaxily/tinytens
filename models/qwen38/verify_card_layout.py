"""Verify the card-layout Qwen3.8-27B pack on the host (no ttnn, no device).

Reads the bank streams written by convert_card_layout.py, undoes the bank order,
decodes the BFP tiles, and compares with the BF16 source. Optionally rebuilds the
dequantised weights in the HF [N, K] orientation for the greedy/KL check.

usage:
  python models/qwen38/verify_card_layout.py --packed weights/qwen38_27b_55bpw_card
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_card_layout as C  # noqa: E402
from pack_qwen38 import is_proj  # noqa: E402
from reference import PREFIX, ShardedWeights  # noqa: E402


def decode_matrix(path, name, fmt_ktnt):
    kt, nt = fmt_ktnt.shape
    idx = C.bank_indices(kt, nt)
    bf = C.bank_formats(fmt_ktnt)
    tiles = np.empty((kt * nt, 32, 32), np.float32)
    with safe_open(path, "pt") as h:
        for b in range(C.BANKS):
            buf = h.get_tensor(f"{name}.bank{b}").numpy()
            off = 0
            for j, ti in enumerate(idx[b]):
                f = int(bf[b, j])
                sz = C.TILE_BYTES[f]
                tiles[ti] = C.unpack_tile_bytes(buf[off:off + sz][None], f)[0]
                off += sz
            if off != buf.size:
                raise SystemExit(f"{name} bank {b}: consumed {off} of {buf.size} bytes")
    K, N = kt * 32, nt * 32
    w_kn = tiles.reshape(kt, nt, 32, 32).transpose(0, 2, 1, 3).reshape(K, N)
    return w_kn


def decode_head(path, shape):
    N, K = shape
    kt, nt = K // 32, N // 32
    fmt = np.zeros((kt, nt), np.uint8)
    idx = C.bank_indices(kt, nt)
    tiles = np.empty((kt * nt, 32, 32), np.float32)
    with safe_open(path, "pt") as h:
        for b in range(C.BANKS):
            buf = h.get_tensor(f"bank{b}").numpy().reshape(-1, C.TILE_BYTES[0])
            tiles[idx[b]] = C.unpack_tile_bytes(buf, 0)
    return tiles.reshape(kt, nt, 32, 32).transpose(0, 2, 1, 3).reshape(K, N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--packed", default="weights/qwen38_27b_55bpw_card")
    ap.add_argument("--old", default="weights/qwen38_27b_55bpw")
    ap.add_argument("--layers", default="", help="comma list, default all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    W = ShardedWeights(a.src)
    meta = json.load(open(os.path.join(a.packed, "packed.json")))
    old = json.load(open(os.path.join(a.old, "packed.json")))
    layers = [int(x) for x in a.layers.split(",")] if a.layers else sorted(int(k) for k in meta["layers"])
    rows = []
    se = sr = 0.0
    for i in layers:
        lw = W.layer(i, torch.bfloat16)
        with safe_open(os.path.join(a.packed, f"layer{i}.fmt.safetensors"), "pt") as h:
            fm = {k: h.get_tensor(k).numpy() for k in h.keys()}
        lse = lsr = 0.0
        for name, t in lw.items():
            if name in fm:
                w_kn = decode_matrix(os.path.join(a.packed, f"layer{i}.safetensors"), name, fm[name])
                ref = t.float().T.numpy()
                lse += float(((w_kn - ref) ** 2).sum())
                lsr += float((ref ** 2).sum())
        rel = (lse / lsr) ** 0.5
        rows.append(dict(layer=i, rel_err_card_layout=rel, rel_err_old_cpu_pack=old["layers"][str(i)]["rel_err"],
                         bpw=meta["layers"][str(i)]["bpw"]))
        se += lse
        sr += lsr
        print(json.dumps(rows[-1]), flush=True)
    res = dict(layers=rows, overall_rel_err=(se / sr) ** 0.5,
               old_mean_rel_err=sum(old["layers"][str(i)]["rel_err"] for i in layers) / len(layers))
    for dst, name in (("embed", PREFIX + "embed_tokens.weight"), ("lm_head", "lm_head.weight")):
        if os.path.exists(os.path.join(a.packed, f"{dst}.safetensors")):
            src = W.get(name, torch.bfloat16).float().T.numpy()
            dec = decode_head(os.path.join(a.packed, f"{dst}.safetensors"), (src.shape[1], src.shape[0]))
            res[dst + "_rel_err"] = float((np.linalg.norm(dec - src) / np.linalg.norm(src)))
            print(dst, res[dst + "_rel_err"], flush=True)
            del src, dec
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
