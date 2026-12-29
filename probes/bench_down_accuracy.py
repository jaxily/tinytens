"""Accuracy and speed tradeoff of the compressed streaming matmul on down_proj (K = 14,336).

Sweeps math fidelity, fp32 destination accumulation, subblock_k and split-K partial
outputs using the multi-layer variant of DRAMStreamingMatmulCompressed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bench_compressed_matmul import run_ct, timed  # noqa: E402
from bfp import pcc  # noqa: E402

def load_matrix(lay, saved, li, p):
    key = f"{li}.{p}"
    enc = saved[p].float().T
    if key + ".k" in lay:
        enc = enc[torch.from_numpy(lay[key + ".k"].astype(np.int64))]
    if key + ".n" in lay:
        enc = enc[:, torch.from_numpy(lay[key + ".n"].astype(np.int64))]
    return enc.contiguous(), lay[key + ".a"]


def thermal():
    out = {}
    for d in sorted(glob.glob("/sys/class/tenstorrent/*")):
        out[os.path.basename(d)] = int(open(os.path.join(d, "tt_therm_trip_count")).read())
    return out


def err(y, r):
    return {"pcc": pcc(y, r), "rel_err": float((y - r).norm() / r.norm()), "finite": bool(y.isfinite().all())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--projs", default="down_proj,gate_proj")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    lay = np.load(args.layout)
    saved = torch.load(os.path.join(args.weights, f"{args.layer}.pt"), mmap=True)
    res = {"thermal_before": thermal(), "runs": []}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    F = ttnn.MathFidelity
    cfgs = [
        ("LoFi sbk32", dict(sbk=32)),
        ("LoFi sbk16", dict(sbk=16)),
        ("LoFi sbk64", dict(sbk=64)),
        ("LoFi fp32 sbk32", dict(sbk=32, fp32=True)),
        ("LoFi fp32 sbk16", dict(sbk=16, fp32=True)),
        ("LoFi fp32 sbk64", dict(sbk=64, fp32=True)),
        ("LoFi split2", dict(sbk=32, split=2)),
        ("LoFi split4", dict(sbk=32, split=4)),
        ("LoFi split8", dict(sbk=16, split=8)),
        ("LoFi fp32 split4", dict(sbk=32, split=4, fp32=True)),
        # custom_mm is documented as LoFi only; these check whether the setting has any effect.
        ("HiFi2 sbk32", dict(sbk=32, fidelity=F.HiFi2)),
        ("HiFi4 sbk32", dict(sbk=32, fidelity=F.HiFi4)),
        ("HiFi2 fp32 sbk32", dict(sbk=32, fidelity=F.HiFi2, fp32=True)),
    ]
    try:
        for p in args.projs.split(","):
            enc, a2d = load_matrix(lay, saved, args.layer, p)
            K, N = enc.shape
            x = torch.randn(1, K).to(torch.bfloat16)
            ref = x.float() @ enc
            y, nb, _, ms = run_ct(dev, x, enc, enc, a2d, 4, 32, args.iters)
            r = dict(proj=p, cfg="stock DRAMStreamingMatmulCompressed", ms=ms, **err(y, ref))
            res["runs"].append(r); print(json.dumps(r), flush=True)
            packed = S.pack_matrix(enc, a2d)
            for name, c in cfgs:
                if (K // 32 // c["sbk"]) % c.get("split", 1):
                    continue
                g = st = None
                try:
                    g = S.Geometry(dev, K, N, **c)
                    g.set_input(x)
                    st = S.Stack(g, [a2d], [packed])
                    fn = st.run()
                    fn(); ttnn.synchronize_device(dev)
                    y = g.output()
                    ms = timed(dev, fn, args.iters)
                    r = dict(proj=p, cfg=name, ms=ms, **err(y, ref))
                except Exception as e:
                    r = dict(proj=p, cfg=name, error=repr(e)[:400])
                res["runs"].append(r); print(json.dumps(r), flush=True)
                if "error" in r:
                    raise SystemExit(f"accelerator error in {name}")
                if st: st.free()
                if g: g.free()
                if any(thermal().values()):
                    raise SystemExit("thermal trip")
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
