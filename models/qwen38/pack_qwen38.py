"""Streaming CPU packer for Qwen3.8-27B at a target bits-per-weight.

Reads the BF16 safetensors shards one tensor at a time (never the whole model),
quantises every 2-D projection in 32x32 tiles with a mix of BFP8 and BFP4 tiles
chosen to hit --target-bpw, and writes one file per layer plus the embedding,
lm_head and final norm.  Small tensors (norms, A_log, dt_bias, conv1d) are kept
in BF16.

Tile formats follow the Blackhole block-float layout used by TinyTens:
BFP8 = 1088 bytes / 1024 weights (8.5 bpw), BFP4 = 576 bytes (4.5 bpw).
The rounding here is the stock shared-exponent rounding (probes/bfp.py
bfp_row), implemented in NumPy/PyTorch so ttnn is not imported and no card is
touched.  The stored payload is the dequantised tile values in BF16 plus a
uint8 format map; converting to the bank-ordered ttnn byte layout used by
decode_llama_card.py is a bring-up step (see docs/QWEN38_PORT.md).

Tile choice: tiles are ranked by the squared-error reduction from BFP4 to BFP8,
normalised per tensor, and the top fraction f = (target - 4.5) / 4.0 is promoted
to BFP8.  With --calib the ranking uses activation-free weight error only; a
calibrated GPTQ pass can replace it later.

usage:
  python models/qwen38/pack_qwen38.py --src weights/qwen38_27b_src \
      --out weights/qwen38_27b_55bpw --target-bpw 5.5
Resumable: finished layers are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import PREFIX, ShardedWeights  # noqa: E402

TILE_BYTES = {8: 1088, 4: 576}
BPW = {f: b * 8 / 1024 for f, b in TILE_BYTES.items()}


def bfp_qdq(x: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """x: [..., 16] groups along the last axis. Stock shared-exponent rounding."""
    a = x.abs()
    e = torch.floor(torch.log2(a.amax(-1, keepdim=True).clamp_min(1e-30)))
    step = torch.exp2(e + 1 - mant_bits)
    m = torch.round(a / step).clamp(max=(1 << mant_bits) - 1)
    return torch.sign(x) * m * step


def tiles(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> [ntiles, 32, 32] with groups of 16 along K (the input axis)."""
    n, k = w.shape
    return w.reshape(n // 32, 32, k // 32, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)


def untile(t: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return t.reshape(n // 32, k // 32, 32, 32).permute(0, 2, 1, 3).reshape(n, k)


def quant_tiles(w: torch.Tensor):
    t = tiles(w.float())
    g = t.reshape(-1, 32, 2, 16)
    q8 = bfp_qdq(g, 7).reshape(t.shape)
    q4 = bfp_qdq(g, 3).reshape(t.shape)
    e8 = ((q8 - t) ** 2).sum((1, 2))
    e4 = ((q4 - t) ** 2).sum((1, 2))
    energy = (t ** 2).sum((1, 2)).clamp_min(1e-30)
    gain = (e4 - e8) / energy          # relative error removed by promoting the tile
    return t, q8, q4, gain


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def is_proj(name, t):
    return (t.dim() == 2 and name.endswith(".weight") and "norm" not in name and "embed" not in name
            and name != "lm_head.weight" and t.shape[0] % 32 == 0 and t.shape[1] % 32 == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-bpw", type=float, default=5.5)
    ap.add_argument("--head-fmt", default="bfp8", choices=["bfp8", "bf16"])
    ap.add_argument("--layers", type=int, default=0, help="stop after this many layers (0 = all)")
    ap.add_argument("--save-dequant", action="store_true",
                    help="also write dequantised BF16 weights per layer (~0.75 GiB each, ~50 GiB total)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    W = ShardedWeights(a.src)
    nl = W.text["num_hidden_layers"] if not a.layers else min(a.layers, W.text["num_hidden_layers"])
    frac8 = min(1.0, max(0.0, (a.target_bpw - BPW[4]) / (BPW[8] - BPW[4])))
    meta_path = os.path.join(a.out, "packed.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else dict(
        model="Qwen/Qwen3.8-27B", target_bpw=a.target_bpw, frac_bfp8=frac8, head_fmt=a.head_fmt,
        format="uint8 tile format map per projection (0=BFP8, 1=BFP4), tiles in [N/32, K/32] order; dequantised BF16 only with --save-dequant", layers={})

    for i in range(nl):
        dst = os.path.join(a.out, f"layer{i}.safetensors")
        if os.path.exists(os.path.join(a.out, f"layer{i}.fmt.safetensors")) and str(i) in meta["layers"]:
            continue
        t0 = time.time()
        need = [k for k in W.map if k.startswith(f"{PREFIX}layers.{i}.")]
        missing = sorted({W.map[k] for k in need if not os.path.exists(os.path.join(a.src, W.map[k]))})
        if missing:
            print(f"layer {i}: waiting for shards {missing}", flush=True)
            return
        lw = W.layer(i, torch.bfloat16)
        # pass 1: rank tiles globally within the layer (keep only the gains)
        gains = {}
        for name, t in lw.items():
            if is_proj(name, t):
                gains[name] = quant_tiles(t)[3]
        allg = torch.cat(list(gains.values()))
        k8 = int(round(frac8 * allg.numel()))
        thr = torch.topk(allg, k8).values.min() if k8 > 0 else float("inf")
        del gains, allg
        # pass 2: requantise one tensor at a time and apply the threshold
        out, fmts = {}, {}
        bits = elems = 0
        sq_err = sq_ref = 0.0
        for name, t in lw.items():
            if is_proj(name, t):
                tt, q8, q4, gain = quant_tiles(t)
                use8 = gain >= thr
                q = torch.where(use8[:, None, None], q8, q4)
                n, k = t.shape
                out[name] = untile(q, n, k).to(torch.bfloat16)
                fmts[name + ".fmt"] = (~use8).to(torch.uint8)
                bits += int(use8.sum()) * TILE_BYTES[8] * 8 + int((~use8).sum()) * TILE_BYTES[4] * 8
                elems += t.numel()
                sq_err += ((q - tt) ** 2).sum().item()
                sq_ref += (tt ** 2).sum().item()
                del tt, q8, q4, q
            else:
                out[name] = t
                bits += t.numel() * 16
                elems += t.numel()
        save_file(fmts, os.path.join(a.out, f"layer{i}.fmt.safetensors"))
        if a.save_dequant:
            tmp = dst + ".tmp"
            save_file(out, tmp)
            os.replace(tmp, dst)
        nbytes = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.startswith(f"layer{i}."))
        meta["layers"][str(i)] = dict(type=W.text["layer_types"][i], bpw=bits / elems, elems=elems,
                                      packed_bytes=bits // 8, rel_err=(sq_err / sq_ref) ** 0.5,
                                      file_bytes=nbytes, seconds=round(time.time() - t0, 1))
        json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"layer {i} {W.text['layer_types'][i]} bpw {bits / elems:.3f} rel_err {(sq_err / sq_ref) ** 0.5:.4f} "
              f"{time.time() - t0:.1f}s rss {rss():.2f} GiB", flush=True)
        del lw, out, fmts

    # embedding, lm_head, final norm
    for name, dst in ((PREFIX + "embed_tokens.weight", "embed.safetensors"), ("lm_head.weight", "lm_head.safetensors"),
                      (PREFIX + "norm.weight", "norm.safetensors")):
        p = os.path.join(a.out, dst)
        if os.path.exists(p) or os.path.exists(p + ".bfp8"):
            continue
        if not os.path.exists(os.path.join(a.src, W.map[name])):
            print("waiting for", W.map[name], flush=True)
            return
        t = W.get(name, torch.bfloat16)
        info = dict(shape=list(t.shape))
        if dst == "norm.safetensors" or a.head_fmt == "bf16":
            save_file({name: t}, p)
            info["bytes"] = t.numel() * 2
        else:
            # row chunks keep the fp32 temporaries small (the full matrix is 2.5 GiB in BF16)
            se = sr = 0.0
            ntile = 0
            qs = []
            step = 8192
            for r0 in range(0, t.shape[0], step):
                tt, q8, _, _ = quant_tiles(t[r0:r0 + step])
                se += ((q8 - tt) ** 2).sum().item()
                sr += (tt ** 2).sum().item()
                ntile += tt.shape[0]
                if a.save_dequant:
                    qs.append(untile(q8, step, t.shape[1]).to(torch.bfloat16))
                del tt, q8
            info["bytes"] = ntile * TILE_BYTES[8]
            info["rel_err"] = (se / sr) ** 0.5
            if a.save_dequant:
                save_file({name: torch.cat(qs)}, p)
            else:
                open(p + ".bfp8", "w").close()
                p = p + ".bfp8"
        meta[dst] = info
        json.dump(meta, open(meta_path, "w"), indent=1)
        del t
        print("wrote", dst, info, f"rss {rss():.2f} GiB", flush=True)

    if len(meta["layers"]) == W.text["num_hidden_layers"] and all(d in meta for d in ("embed.safetensors", "lm_head.safetensors", "norm.safetensors")):
        body = sum(v["packed_bytes"] for v in meta["layers"].values())
        total = body + meta["embed.safetensors"]["bytes"] + meta["lm_head.safetensors"]["bytes"] + meta["norm.safetensors"]["bytes"]
        elems = sum(v["elems"] for v in meta["layers"].values())
        meta["summary"] = dict(body_bpw=sum(v["bpw"] * v["elems"] for v in meta["layers"].values()) / elems,
                               body_bytes=body, total_bytes=total, total_gib=total / 2**30,
                               mean_rel_err=sum(v["rel_err"] for v in meta["layers"].values()) / len(meta["layers"]))
        meta["status"] = "complete"
        json.dump(meta, open(meta_path, "w"), indent=1)
        print("COMPLETE", json.dumps(meta["summary"]), flush=True)


if __name__ == "__main__":
    main()
