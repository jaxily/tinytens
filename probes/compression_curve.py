"""Step 1: bfp2/bfp4/bfp8 per-tile compression curve and Hadamard rotation study.

Uses real packed tile sizes (bfp8 1088 B, bfp4 576 B, bfp2 320 B). The byte
estimate inside CompressedTensorAssigner (COMPRESSED_BYTES_PER_ELEM) leaves out
the exponent bytes, so it is reported separately for reference only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bfp import (  # noqa: E402
    FMT_INDEX, PROJS, Weights, assemble, assign, assign_bytes, pcc, proj_name,
    project_70b, qdq, rot_k, rot_n, tile_pcc, unrot_k, unrot_n,
)

DEFAULT_SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/"
    "a2856192dd7c25b842431f39c179a6c2c2f627d1"
)
THRESHOLDS = [0.97, 0.95, 0.93, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85, 0.80]


def rotation_variants(w):
    yield "none", w, lambda q: q
    for n in (16, 32, 128, 1024):
        yield f"K{n}", rot_k(w, n), (lambda q, n=n: unrot_k(q, n))
    for n in (16, 32):
        yield f"N{n}", rot_n(w, n), (lambda q, n=n: unrot_n(q, n))
    yield "K32+N32", rot_n(rot_k(w, 32), 32), (lambda q: unrot_k(unrot_n(q, 32), 32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--layers", default="0,16,31")
    ap.add_argument("--out", default="curve.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    W = Weights(args.snap)
    layers = [int(x) for x in args.layers.split(",")]

    agg = {t: {} for t in THRESHOLDS}
    per_tensor = []
    rot = {}
    for L in layers:
        for p, _ in PROJS:
            w = W.kn(proj_name(L, p))
            qs = {f: qdq(w, f) for f in ("bfp2", "bfp4", "bfp8")}
            sc = {f: tile_pcc(w, qs[f]) for f in ("bfp2", "bfp4")}
            s2 = sc["bfp2"]
            row = {
                "layer": L, "proj": p, "shape": list(w.shape),
                "bfp2_pcc": pcc(w, qs["bfp2"]), "bfp4_pcc": pcc(w, qs["bfp4"]),
                "bfp2_tile_pcc_p05": float(s2.quantile(0.05)),
                "bfp2_tile_pcc_med": float(s2.median()),
                "bfp2_tile_pcc_p95": float(s2.quantile(0.95)),
                "bfp2_tile_pcc_max": float(s2.max()),
            }
            per_tensor.append(row)
            print(f"L{L:02d} {p:9s} {tuple(w.shape)} bfp2={row['bfp2_pcc']:.4f} bfp4={row['bfp4_pcc']:.4f} "
                  f"tiles p05/med/p95/max={row['bfp2_tile_pcc_p05']:.3f}/{row['bfp2_tile_pcc_med']:.3f}/"
                  f"{row['bfp2_tile_pcc_p95']:.3f}/{row['bfp2_tile_pcc_max']:.3f}", flush=True)
            for t in THRESHOLDS:
                a = assign(sc, t)
                d = agg[t].setdefault(p, {"bytes": 0, "elems": 0, "bfp2": 0, "bfp4": 0, "bfp8": 0, "err": 0.0, "en": 0.0})
                d["bytes"] += assign_bytes(a)
                d["elems"] += w.numel()
                for f in ("bfp2", "bfp4", "bfp8"):
                    d[f] += int((a == FMT_INDEX[f]).sum())
                q = assemble(qs, a)
                d["err"] += float(((q - w) ** 2).sum())
                d["en"] += float((w ** 2).sum())
            if p in ("q_proj", "gate_proj", "down_proj"):
                for name, wr, inv in rotation_variants(w):
                    q = inv(qdq(wr.contiguous(), "bfp2"))
                    tp = tile_pcc(w, q)
                    rot.setdefault(name, []).append({
                        "layer": L, "proj": p, "pcc": pcc(w, q), "tile_med": float(tp.median()),
                        "rel_mse": float(((q - w) ** 2).sum() / (w ** 2).sum()),
                    })
            del w, qs

    curve = []
    print("\nthreshold  bpw(sample)  bpw(70B body)  70B GB  bfp2%  bfp4%  bfp8%  relMSE")
    for t in THRESHOLDS:
        d = agg[t]
        tot = {k: sum(v[k] for v in d.values()) for k in ("bytes", "elems", "bfp2", "bfp4", "bfp8", "err", "en")}
        nt = tot["bfp2"] + tot["bfp4"] + tot["bfp8"]
        by = {p: v["bytes"] * 8 / v["elems"] for p, v in d.items()}
        b70, g70 = project_70b(by)
        legacy = sum(tot[f] * 1024 * c for f, c in (("bfp2", .25097), ("bfp4", .50097), ("bfp8", 1.088))) * 8 / tot["elems"]
        r = {"threshold": t, "bpw_sample": tot["bytes"] * 8 / tot["elems"], "bpw_70b_body": b70, "gb_70b": g70,
             "bpw_assigner_estimate": legacy, "frac": {f: tot[f] / nt for f in ("bfp2", "bfp4", "bfp8")},
             "rel_mse": tot["err"] / tot["en"], "bpw_by_proj": by}
        curve.append(r)
        print(f"{t:9.2f}  {r['bpw_sample']:10.2f}  {b70:12.2f}  {g70:6.1f}  " + "  ".join(f"{100*r['frac'][f]:5.1f}" for f in ("bfp2", "bfp4", "bfp8")) + f"  {r['rel_mse']:.4f}")

    mixed = {p: (2.5 if g == "mlp" else 4.5) for p, g in PROJS}
    print("BFP4 attn + BFP2 MLP -> 70B body bpw %.2f, total %.1f GB" % project_70b(mixed))
    print("\nHadamard rotation (BFP2), mean over sampled tensors:")
    rsum = {}
    for k, v in rot.items():
        rsum[k] = {m: float(np.mean([x[m] for x in v])) for m in ("pcc", "tile_med", "rel_mse")}
        print(f"  {k:8s} pcc={rsum[k]['pcc']:.4f} tile_med={rsum[k]['tile_med']:.4f} rel_mse={rsum[k]['rel_mse']:.4f}")
    with open(args.out, "w") as f:
        json.dump({"per_tensor": per_tensor, "curve": curve, "rotation_mean": rsum, "rotation": rot}, f, indent=1)


if __name__ == "__main__":
    main()
